---
title: "面向 Agentic RL 的轻量化训推协同调度与一致性保障框架（SGLang × ms-swift / Miles）"
date: 2026-12-16T13:30:00+08:00
slug: "agentic-rl-co-scheduling-consistency-sglang-miles"
summary: "围绕多轮交互 Agentic RL 在同步采样长尾 Bubble 与异步采样双层权重版本漂移之间的核心矛盾，探讨基于 SGLang × ms-swift / Miles 的细粒度样本/轮次级权重版本追踪、统一轻量化训推协同调度器，以及端到端 Time-to-Quality 实证评估方案。"
tags: ["Agentic RL", "SGLang", "Miles", "ms-swift", "RL Post-Training", "Weight Sync", "Mooncake"]
categories: ["RL Post-Training Systems"]
math: true
ShowToc: true
TocOpen: true
---

> **课题方向**：面向 Agentic RL 的轻量化训推协同调度与一致性保障框架（`SGLang × ms-swift / Miles`）

---

## 一、为什么选择这个课题？（研究兴趣与问题理解）

我近期在趋境科技（Approaching.AI）实习及参与开源社区（SGLang、SGLang-Omni、Mooncake、腾讯混元 UniRL、Relax、AReno）的核心工作，都聚焦在 **LLM 强化学习后训练系统（RL Post-Training Systems）** 与 **SGLang 推理/传输引擎** 的交叉地带。在实战中我深刻体会到，当 RL 从单轮推理（如 Math GRPO）演进到 **多轮交互的 Agentic RL（如 Deep Research、SWE-agent、多轮 Tool-use）** 时，系统瓶颈与算法稳定性的矛盾被急剧放大：

1. **多轮交互长尾导致同步采样（Sync / Colocated）效率骤降**：Agentic RL 的每条轨迹包含多轮 `LLM 生成 -> 环境/工具执行 -> 观测拼接`，不同样本的轮数与环境响应时间方差极大。在共卡同步模式下，整个集群必须等待最慢的长尾轨迹完成后才能调用 SGLang `release_memory_occupation()` 切回训练，产生严重的推理尾阶段空闲（Rollout Bubble）。
2. **异步采样（Async / Disaggregated）引入双层权重版本漂移（Policy Staleness）**：为消除长尾 Bubble 而采用训推分离与异步采样后，不仅存在**轨迹间陈旧度**（样本由旧版本 $v_{t-\tau}$ 生成、在第 $t$ 步训练消费），在多轮 Agentic 场景下还会出现**轨迹内跨轮次版本撕裂**（同一条轨迹前几轮由 $v_k$ 生成，中间触发权重更新后，后几轮由 $v_{k+1}$ 生成）。若缺乏细粒度的样本/Turn 级权重版本追踪与行为策略概率（`behavior_logprobs`）一致性契约，极易引发重要性采样比率失真甚至训练崩溃。
3. **缺乏面向“达到相同训练效果所需时间（Time-to-Quality）”的系统化量化准则**：异步采样、高频权重同步与更大的推理配比虽然能提升表面采样吞吐（`tok/s`），但往往伴随样本陈旧度升高或权重传输停顿，导致单步样本效率（Sample Efficiency）下降。如何在固定模型与任务上，通过轻量化的调度与版本追踪机制，摸清 **「同步 vs. 异步采样」、「权重更新频率」与「训推资源配比」** 对端到端 Time-to-Quality 的真实帕累托前沿，是目前 `SGLang × ms-swift / Miles` 生态极具高价值的工程与研究问题。

我在 **UniRL**（解决 SGLang+FSDP 共卡显存生命周期与多轮 Agentic 上下文预算）、**Relax**（解决全异步 Rollout 下的零拷贝权重同步与锁竞争）以及 **SGLang / Mooncake** 上的积累，恰好与本课题的各个技术环节高度契合，因此非常希望在 Zhichen Zeng 老师的指导下将该课题扎实落地。

---

## 二、与课题直接相关的过往经历与开源作品

- **个人 GitHub 主页**：[github.com/Dayuxiaoshui](https://github.com/Dayuxiaoshui)（`sgl-project/sglang-omni` Maintainer，`kvcache-ai/Mooncake` TE/TENT Maintainer，`sgl-project/sglang`、`Tencent-Hunyuan/UniRL`、`redai-studio/Relax`、`inclusionAI/AReno` 贡献者）
- **个人技术博客与 PR 看板**：[dayuxiaoshui.github.io](https://dayuxiaoshui.github.io)

### 1. 腾讯混元 UniRL：Agentic RL 下 SGLang + FSDP 共卡显存生命周期与多轮上下文预算

- **PR 链接**：[Tencent-Hunyuan/UniRL#528](https://github.com/Tencent-Hunyuan/UniRL/pull/528)（已合入）
- **核心工作**：修复 Deep Research 多轮 Agentic RL 训练中 SGLang 与 FSDP 共卡时 `sleep` 不释放显存的缺陷。打通 SGLang `enable_memory_saver` 与 CPU 权重备份，将 KV 池扩大 **1.46×**，并设计了 **fail-closed 显存释放/恢复契约校验**（对释放字节数、睡眠态占用上限及唤醒后可用空间进行强校验），在 2×H20 上以 `81 / 97.9 GiB` 唤醒峰值稳定运行；同时构建了多轮 rollout 上下文预算机制（长观测截断、按剩余上下文钳制 `max_new_tokens`、新增 `overflow` 终止态与 `mask_overflow_loss` 梯度掩码）。

### 2. Relax RL 后训练框架：全异步（Fully Async）零拷贝权重同步与发布锁解耦

- **Issue & PR 链接**：[redai-studio/Relax#845](https://github.com/redai-studio/Relax/issues/845)、[redai-studio/Relax#887](https://github.com/redai-studio/Relax/pull/887)
- **核心工作**：
  - **设计基于 Mooncake-TENT 的分布式权重同步（DCS）零拷贝原位直写架构**（[Issue #845](https://github.com/redai-studio/Relax/issues/845)）：无需额外 staging 显存与 NCCL 通信组重建，在 8×H20 上实测 Qwen3-32B NVLink 原位直写达 **394 GB/s**，Actor 训练 **0 阻塞**。
  - **实现全异步弹性 Rollout 下的种子权重克隆与锁竞争优化**（[PR #887](https://github.com/redai-studio/Relax/pull/887)）：基于 PyTorch `memory_snapshot()` 提取物理 `cudaMalloc` 段并实现同段连续参数区间合并（Span Coalescing）；将目标探活与 MR 预热移出 `_weight_sync_lock` 关键路径，构建三态安全回退状态机。在双机 16×H20 Qwen3.5-35B-A3B（71.9 GB）上达到 **96.6 GB/s** 传输带宽，并将 Actor 权重发布锁等待时间降低 **6.1×**（`8.36 s → 1.37 s`）。

### 3. SGLang 与 Mooncake TENT 传输引擎核心贡献

- **SGLang PD 分离 TENT 后端**：[sgl-project/sglang#47025](https://github.com/sgl-project/sglang/pull/47025)（抽象 `KVTransferEngine` 与前/后台 `TransferIntent` 标记，网卡拥塞下传输延迟降低 **40%–45%**）
- **SGLang & Mooncake 拓扑感知选路 `closest_tier_only`**：[sgl-project/sglang#52946](https://github.com/sgl-project/sglang/pull/52946)（已合入）、[kvcache-ai/Mooncake#5726](https://github.com/kvcache-ai/Mooncake/pull/5726)（已合入，8×H20 + 4×400G CX7 3:1 incast 下 PFC 暂停帧从 `161,667` 清零，P99 尾延迟从 `2.91 ms` 降至 `544 µs`）
- **Mooncake TENT 批处理与路由热路径优化**：[kvcache-ai/Mooncake#5992](https://github.com/kvcache-ai/Mooncake/pull/5992)（`submitTransfer` CPU 开销降低 **65%–67%**，双机 16×H20 Qwen3-32B 实测 TTFT P50 `26.94 ms`、吞吐 `3,133 tok/s`）
- **SGLang-Omni 多模态推理优化**：[sgl-project/sglang-omni#3496](https://github.com/sgl-project/sglang-omni/pull/3496)（breakable prefill CUDA Graph 与流隔离，H200 吞吐 **+19.6%**，已合入）及 PR [#2871](https://github.com/sgl-project/sglang-omni/pull/2871)、[#2644](https://github.com/sgl-project/sglang-omni/pull/2644)、[#2676](https://github.com/sgl-project/sglang-omni/pull/2676)、[#2688](https://github.com/sgl-project/sglang-omni/pull/2688)、[#2689](https://github.com/sgl-project/sglang-omni/pull/2689) 等均已合入。

---

## 三、初步提案：解题思路与结题方案

本课题的核心目标是：**在 `SGLang × ms-swift / Miles` 技术栈上，构建一套轻量、非侵入的 Agentic RL 训推协同调度与权重版本一致性保障层，并在固定模型和任务上系统性评估不同策略到达相同训练效果的端到端时间（Time-to-Quality）。**

### 1. 核心架构与解题思路（三大模块）

#### 模块一：细粒度样本/轮次级权重版本追踪器（Weight Version Provenance & Consistency Contract）

- **版本原子戳绑定**：在 Trainer 向 SGLang Rollout Engine 推送权重（`update_weights`）时维护单调递增的 `weight_version = v`。SGLang 每次生成返回时携带当前推理引擎的 `weight_version`。
- **Agentic 多轮版本记录**：针对一条包含 $T$ 个 Turn 的 Agentic Trajectory，在样本元数据中完整记录版本谱系：

$$\text{Meta}(\tau) = \bigl\{\, v_{\text{start}},\; v_{\text{end}},\; \text{turn\_versions}: [v_1, \dots, v_T],\; \text{behavior\_logprobs} \,\bigr\}$$

- **可插拔的一致性保障策略**：
  1. **Strict Trajectory-Consistent（排空切换）**：更新权重前暂停新请求准入，等待 inflight 轮次排空后原子切换权重；
  2. **Prefix-Preserving Rollover（跨版本无缝续推）**：允许长轨迹跨权重版本继续生成，但每个 Turn 严格绑定生成时刻权重 $v_i$ 下的 `behavior_logprobs`，在训练端配合 Token-level 重要性采样裁剪（IS Clipping / Truncated IS）修正偏置；
  3. **Staleness Gate（最大陈旧度契约）**：训练消费前校验样本滞后步数 $\Delta v = v_{\text{trainer}} - v_{\text{sample}} \le \tau_{\max}$，对超界陈旧样本支持丢弃（Drop）或指数衰减降权（Decay）。

#### 模块二：统一轻量化训推协同调度器（Unified Co-Scheduling Controller）

将三种训推协同模式封装在统一调度接口下，保证对比实验严格控制变量：

1. **Sync Colocated（共卡同步，$\Delta v = 0$）**：基于 SGLang `enable_memory_saver` 实现训推分时复用与 fail-closed 显存校验；
2. **Bounded-Async Disaggregated（有界半异步，$\Delta v \le \tau_{\max}$）**：训推物理分卡（$N_{\text{train}} : N_{\text{rollout}}$），通过版本栅栏控制训练与采样的最大步差，当采样超前时自动触发反压（Backpressure），当训练等待时优先拉取最新版本样本；
3. **Fully Async Streaming（全异步流式）**：将权重准备与预热移出锁关键路径，Rollout 持续向版本感知的优先级缓冲池（Version-Aware Replay Buffer，LIFO / Fresh-first 策略）写入样本，最小化 Trainer 空闲等待。

#### 模块三：端到端 Time-to-Quality 评测基准与可观测性面板

在训练循环中内置轻量级 Profiler 与 Telemetry，实时导出：

- **权重版本分布直方图**：每个 Training Step 消费样本的 Mean / Max / P99 Staleness（$\Delta v$）及跨版本轨迹占比（Intra-trajectory Drift Rate）；
- **时间分解（Time Breakdown）**：Rollout 有效耗时、长尾等待 Bubble 时间、Weight Sync 传输与锁等待时间、Trainer 计算与等待饥饿时间（Starvation Time）；
- **Time-to-Quality 曲线**：以 **Wall-clock Time（秒）** 为横轴、Validation Reward / Pass@1 为纵轴，精确测量达到相同目标准确率 $R^*$ 所需的真实墙钟时间。

### 2. 实验矩阵与结题交付规划

在固定模型（如 `Qwen2.5-7B-Instruct` 或 `Qwen3-8B`）与固定 Agentic RL 任务（如多轮代码执行 Tool-integrated Math Reasoning 或 Search Agent 任务）上，开展三组核心正交实验：

| 实验维度 | 对比变量设计 | 核心观测问题 |
| :--- | :--- | :--- |
| **1. 同步 vs. 异步采样** | Colocated Sync ($\tau = 0$) vs. Disaggregated Sync vs. Bounded Async ($\tau_{\max} \in \{1, 2, 4\}$) vs. Fully Async | 异步采样省下的长尾 Bubble 时间，是否能抵消 Off-policy 陈旧度带来的单步样本效率损耗？最优 $\tau_{\max}$ 在哪里？ |
| **2. 权重更新频率 $f_{\text{sync}}$** | 每 $\{1, 2, 4, 8\}$ 个训练步向 SGLang 同步一次权重；对比排空切换 vs. 跨版本续推 | 高频同步带来的传输/排空开销 vs. 低频同步带来的策略滞后，何种频率下 Time-to-Quality 最短？ |
| **3. 训推资源配比 $N_{\text{train}} : N_{\text{rollout}}$** | 在固定总卡数（如 8 卡）下对比 `6:2`、`4:4`、`2:6` 配比 | 如何在“Trainer 饥饿（推理卡不足）”与“队列积压导致高陈旧度（推理卡过多）”之间找到平衡点，并给出基于吞吐比与队列水位的配比经验公式？ |

**预期结题交付物**：

1. 合入上游（`Miles / ms-swift × SGLang`）的轻量化训推协同调度与样本/轮次级权重版本追踪模块代码及单元测试；
2. 一键可复现的 Agentic RL 训推协同 Benchmark 脚本与版本监控工具；
3. 一份详实的 **《Agentic RL 下同步/异步采样、权重更新频率与训推配比的 Time-to-Quality 实证分析报告》**，为社区提供可落地的配置准则。

---

## 四、希望在课题中深入探索的问题

1. **多轮 Agentic 轨迹内的“跨版本无缝续推”边界**：当一条耗时较长的多轮工具调用轨迹在执行中途遇到 SGLang 权重热更新时，直接沿用旧轮次的 Prefix KV Cache 并用新权重继续生成后续轮次（配合 Turn 级 `behavior_logprobs` 修正），相比等待排空或中断重跑，在多大的权重步差 $\Delta v$ 内能够保持梯度无偏且不破坏训练收敛？
2. **基于样本陈旧度水位（Staleness Watermark）的自适应背压与动态资源调配**：能否根据消费队列中样本的实时平均版本滞后 $\bar{\tau}$ 和 Trainer 饥饿率，自动调节 SGLang 采样并发度或触发部分共卡角色的动态弹性切换（Elastic Role Switching），从而无需人工穷举即可收敛到最优的训推配比？
