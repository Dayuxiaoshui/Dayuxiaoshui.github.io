---
title: "核心开源项目与 PR 档案"
description: "主要参与开源项目（SGLang-Omni · SGLang · Mooncake · Relax · AReno）与代表性 PR / 工程记录"
ShowToc: true
TocOpen: true
hidemeta: true
---

<div class="role-badges">
  <a class="role-badge" href="https://github.com/sgl-project/sglang-omni">SGLang-Omni · Maintainer</a>
  <a class="role-badge" href="https://github.com/kvcache-ai/Mooncake">Mooncake (TE / TENT) · Maintainer</a>
  <a class="role-badge" href="https://github.com/sgl-project/sglang">SGLang · Contributor</a>
  <a class="role-badge" href="https://github.com/redai-studio/Relax">Relax · Contributor</a>
  <a class="role-badge" href="https://github.com/inclusionAI/AReno">AReno · Contributor</a>
</div>

下面汇总我在五个核心开源项目（**SGLang-Omni**、**SGLang**、**Mooncake**、**Relax**、**AReno**）及其他 AI 系统 / 编译器项目中的代表性架构设计与已落地 PR。

---

## 1. SGLang-Omni（Maintainer）

**仓库**：[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni) — 面向实时多模态（ASR / TTS / Omni）交互的高性能推理运行时。

- **Ming-Omni-TTS 流式推理与 CUDA Graph 加速**（[PR #3496](https://github.com/sgl-project/sglang-omni/pull/3496)，已合入）：启用 breakable prefill CUDA Graph，将 stop head 移出 tail graph 以重叠声学步，并隔离 AudioVAE CUDA Stream；H200 实测吞吐提升 **+19.6%**。
- **MiniCPM-o Code2Wav 调制预计算与编译预热**（[PR #2871](https://github.com/sgl-project/sglang-omni/pull/2871)，已合入）：预计算 Euler 网格 adaLN 调制（单次调用减少 430 个 kernel launch），并按服务 shape 预热 `torch.compile`，端到端延迟降低 **9%–10%**。
- **Voxt 原生 C++/MLX 无 Python 流式语音运行时**：将 4 款语音模型迁移至纯 C++/MLX 流式服务：
  - `MOSS-Transcribe-Diarize`（[PR #2644](https://github.com/sgl-project/sglang-omni/pull/2644)，已合入，提速 **39%**）
  - `Nemotron 0.6B RNNT`（[PR #2676](https://github.com/sgl-project/sglang-omni/pull/2676)，已合入，**64× RTF**、提速 **2.1×**）
  - `SenseVoice Small + Silero VAD`（[PR #2688](https://github.com/sgl-project/sglang-omni/pull/2688)，已合入，**159× RTF**、提速 **4.1×**，内存从 12.17 GB 降至 **2.58 GB**）
  - `Parakeet TDT 0.6B v3`（[PR #2689](https://github.com/sgl-project/sglang-omni/pull/2689)，已合入，**139× RTF**、提速 **2.5×**）
- **Whisper ASR / AuK TTS / LLaDA2-Uni MoE 并行与引擎架构**：
  - Whisper ASR 分桶 encoder CUDA Graph、原子化 prefill 请求合并、QKV 融合与 FlashInfer LayerNorm（并发吞吐 **+71%**，已合入）；抽取 `SGLangGenerationEngineBuilder` 统一重构 4 条 ASR 流水线；
  - AuK TTS DiT block 融合与分桶 CUDA Graph Euler 步重放（已合入）；
  - 为 LLaDA2-Uni MoE 实现张量并行（TP=2 显存减半至 15.2 GB，详见[博客记录](/posts/sglang-omni-llada2-uni-tensor-parallelism/)）；新增 `sgl-omni check-gpu` 诊断 CLI。

---

## 2. SGLang（Contributor）

**仓库**：[sgl-project/sglang](https://github.com/sgl-project/sglang) — 高性能大模型与多模态服务框架。

- **PD 分离下一代传输引擎 Mooncake TENT 后端**（[PR #47025](https://github.com/sgl-project/sglang/pull/47025) & [PR #52946](https://github.com/sgl-project/sglang/pull/52946)，已合入）：抽象 `KVTransferEngine` 接口与前/后台 `TransferIntent` 标记，支持按网卡积压与实测带宽的多 NIC 分摊及 QP pool 隔离，并默认开启 `closest_tier_only` 拓扑选路；网卡拥塞下 KV 传输延迟较经典 TE 降低 **40%–45%**（详见[博客长文](/posts/sglang-mooncake-tent-rdma-incast-gpu-topology/)）。
- **扩散语言模型（dLLM）采样支持**：为 SGLang dLLM 推理路径引入 per-request `temperature / top-p / top-k` 采样，LLaDA2.1-mini 在 GSM8K 16 次多数投票准确率从 greedy 的 **0.870 提升至 0.943**，吞吐保持 greedy 的 **85%–94%**（详见[博客长文](/posts/sglang-dllm-temperature-sampling-pitfalls/)）。
- **Diffusion VAE 解码加速与缓存正确性**：将 Wan VAE 快速路径推广至 Qwen-Image VAE（融合 RMSNorm+SiLU、消除 causal-conv 搬运与 NCHW 回退），手写 Triton NHWC nearest upsample 核函数（较 aten NHWC 提速 **~7.5×**），全链路保持 `channels_last` 使 29 处融合全部命中；修复 MiniMax-H3 AdaLN 缓存重建事务性崩溃（均已合入）。

---

## 3. Mooncake（Maintainer — TE / TENT）

**仓库**：[kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) — Kimi 大模型推理架构底层以 KV Cache 为中心的高速传输与存储平台。

- **TENT `closest_tier_only` GPU 拓扑感知 RDMA 选路**（[PR #5726](https://github.com/kvcache-ai/Mooncake/pull/5726)，已合入）：将发送侧与接收侧网卡均收敛至最近拓扑层（PIX），彻底消除跨 PCIe Root Complex 远端 DMA 慢排空引发的 PFC 反压；在 `8×H20 + 4×400G CX7` 3:1 incast 实测中，**PFC 暂停帧从 161,667 降至 0**，尾延迟 P99 由 **2.91 ms 降至 544 µs**。
- **TENT 离散 KV 块 RDMA 批量提交与路由热路径优化**（[PR #5992](https://github.com/kvcache-ai/Mooncake/pull/5992)）：从 `BufferDesc` 缓存内存类型以消除逐请求 `cuPointerGetAttributes` 查询，跨 batch 复用 `SegmentDesc` 快照与 `RouteHint`，以扁平向量替代 `commitPreparedSubmit` 中 4 个哈希映射并限流 CQ 超时扫描；`submitTransfer` CPU 开销降低 **65%–67%（~3.0×）**，跨机传输延迟降低 **35%–45%**，双机 16×H20 Qwen3-32B（TP8 1P1D）实测 TTFT P50 **26.94 ms**、吞吐 **3,133 tok/s**。
- **沐曦 MACA C500 异构 GPU 全栈适配**（6 个 PR 合入上游）：打通 Transfer Engine（`maca_transport` 节点内 P2P 4 MiB 达 **63.85 GB/s**）、PG 双模式与 EP 专家并行 P2P 快速路径（4 卡 dispatch+combine 达 **9.09 GB/s**）。
- **Rust Store 零拷贝批量 API 与 PG 容错恢复**：为 Rust Store 新增 `batch_put_from` / `batch_get_into` / `batch_is_exist`（`batch_is_exist(64)` 提速 **26×**，已合入）；为 PG 实现 `ConnectionPoller` 探活、故障 Rank 剔除与降级集合通信恢复。

---

## 4. Relax（RL 后训练框架贡献）

**仓库**：[redai-studio/Relax](https://github.com/redai-studio/Relax) — 大规模强化学习后训练框架。

- **基于 Mooncake-TENT 的零拷贝分布式权重同步（DCS）与分级热备架构**（[Issue #845](https://github.com/redai-studio/Relax/issues/845)）：设计 0 额外 staging 显存、免 NCCL 重建的原位权重直写与 L1（Peer GPU）/ L2（Host Pinned DRAM）热备方案；8×H20 实测 Qwen3-32B NVLink 原位直写达 **394 GB/s**，故障恢复较本地 NVMe 提速 **77.8×–130.8×**，Actor 训练 0 阻塞。
- **全异步（Fully Async）弹性 Rollout 扩容种子权重克隆**（[PR #887](https://github.com/redai-studio/Relax/pull/887)）：基于 PyTorch `memory_snapshot()` 提取物理段并实现连续参数区间合并（**Span Coalescing**），将目标探活与 MR 预热移出 `_weight_sync_lock` 关键路径并构建三态安全回退；双机 16×H20 实测 Qwen3.5-35B-A3B（71.9 GB）克隆带宽达 **96.6 GB/s**，Actor 发布锁等待时间降低 **6.1×（8.36 s → 1.37 s）**。

---

## 5. AReno（RL 后训练与多模态 / MTP 引擎贡献）

**仓库**：[inclusionAI/AReno](https://github.com/inclusionAI/AReno) — 易用、高效的单机与分布式 RL 后训练扩展工具链。

- **MTP 训练损失与投机解码（Speculative Decoding）集成**（[RFC Issue #545](https://github.com/inclusionAI/AReno/issues/545)、[PR #550](https://github.com/inclusionAI/AReno/pull/550) 已合入、[PR #600](https://github.com/inclusionAI/AReno/pull/600)）：为 `bailing_v3` 实现 Multi-Token Prediction (MTP) 训练损失与投机解码支持，并在重计算分块（recomputed chunks）中分块投影 MTP loss logits 以大幅降低峰值激活显存。
- **LoRA-FA 激活显存优化**（[PR #622](https://github.com/inclusionAI/AReno/pull/622)，已合入）：新增可选 `LoRA-FA`（Frozen-A）训练模式，显著降低适配器微调时的激活内存占用。
- **MiniCPM-V 4.6 多模态 RL 与断点续训支持**（[PR #455](https://github.com/inclusionAI/AReno/pull/455) & [PR #505](https://github.com/inclusionAI/AReno/pull/505)，均已合入）：完整打通 MiniCPM-V 4.6 图文多模态强化学习训练与 checkpoint 断点恢复链路。

---

## 其他代表性开源贡献

- **腾讯混元 UniRL**（[Tencent-Hunyuan/UniRL PR #528](https://github.com/Tencent-Hunyuan/UniRL/pull/528)，已合入）：修复 Deep Research Agentic RL 中 SGLang 与 FSDP 共卡时 sleep 不释放显存的问题，启用 `enable_memory_saver` + CPU 权重备份（KV 池扩大 **1.46×**）与 fail-closed 显存契约校验，并建立多轮 rollout 上下文预算与 `mask_overflow_loss` 梯度掩码。
- **Apache TVM & TileLang**（[apache/tvm](https://github.com/apache/tvm) · [tile-ai/TileLang](https://github.com/tile-ai/TileLang)，均已合入）：实现 Relax/ONNX/TOPI `image.resize3d`、5D Resize、ConvTranspose 3D 等算子，修复 TVM-FFI `c_class` 对齐；为 TileLang 扩展 `T.cumsum` 的 `BufferRegion` 输入与形状推断。
- **飞桨 GraphNet**（[PaddlePaddle/GraphNet](https://github.com/PaddlePaddle/GraphNet)，已合入）：实现 `MultiDtypeGenerator` 与 Error-aware Speedup Score 评估指标，支撑 2.7K+ 计算图标准化评测。
