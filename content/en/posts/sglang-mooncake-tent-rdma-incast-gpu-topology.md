---
title: "From Integrating Mooncake TENT into SGLang to Fixing RDMA Incast: Why Multi-NIC Scheduling Cannot Ignore GPU Topology"
date: 2026-11-22T12:07:50+08:00
slug: "sglang-mooncake-tent-rdma-incast-gpu-topology"
summary: "Deep dive into integrating Mooncake TENT as a PD disaggregation backend in SGLang (PR #47025) and eliminating 161,667 PFC pause frames down to 0 via closest_tier_only PIX-tier NIC selection (Mooncake PR #5726 & SGLang PR #52946)."
tags: ["SGLang", "Mooncake", "TENT", "RDMA", "PD Disaggregation"]
categories: ["LLM Inference & Transport"]
math: false
ShowToc: true
TocOpen: false
---

> **Language Note**: This technical post is currently written in **Chinese** (originally published on [Zhihu Column](https://zhuanlan.zhihu.com/p/2107806756848006821)). An English summary is provided below, followed by the full Chinese engineering write-up, benchmarks, and code snippets.
>
> **Executive Summary**: Deep dive into integrating Mooncake TENT as a PD disaggregation backend in SGLang (PR #47025) and eliminating 161,667 PFC pause frames down to 0 via closest_tier_only PIX-tier NIC selection (Mooncake PR #5726 & SGLang PR #52946).

---

最近一段时间，我们围绕 Mooncake TENT 和 SGLang PD 分离做了两件事：

1. 把 TENT 作为可选传输引擎接入 SGLang，让 PD 之间的 KV 传输能够使用 TENT 的 RDMA、NVLink、多网卡调度和请求优先级能力([https://github.com/sgl-project/sglang/pull/47025](https://github.com/sgl-project/sglang/pull/47025))；
2. 在真实 GPU incast 测试中发现并修复了一类网卡选择问题：传输引擎虽然做了负载均衡，却可能把数据交给离 GPU 更远的网卡，最终引发 PFC、带宽饥饿和尾延迟。

这篇文章记录整个过程。实际结果要复杂得多，也更有意思：

- 在网卡拥塞时，TENT 曾把部分 KV 传输耗时降低约 40%–45%，但端到端 TTFT 并没有同步下降；
- 小 block 场景下，Python 提交开销一度让 TENT 比经典 TE 慢约 28%；
- 在这次 closest-tier 优化中，默认调度模式的 3:1 聚合带宽从 52.4 GB/s 降到了 48.7 GB/s，但 PFC pause frame 从 161667 降到了 0，三个发送端也从严重的带宽不均变成近似公平。

这些看似矛盾的数据，恰好说明了传输优化中最重要的一件事：**先找到真正的瓶颈，再谈优化。**

### 为什么要把 TENT 接入 SGLang

PD 分离把一次推理拆成两个阶段：

- Prefill 实例处理输入 prompt，生成初始 KV Cache；
- Decode 实例接收 KV Cache，并持续生成后续 token。

两者解耦后，可以分别扩缩容和选择并行策略，但中间多了一条关键数据通路：Prefill 生成的大量 KV，必须及时、可靠地搬到 Decode。

在 SGLang 的 Mooncake PD 路径里，数据面大体是：

```text
Decode                         Prefill
  |                               |
  | 注册 KV / AUX 等目标内存        |
  |                               |
  | 发送 session、地址和布局信息 --> |
  |                               |
  |                               | 完成 Prefill 计算
  |                               |
  |                               | 按目标地址执行批量 WRITE
  |                               |
  | <--------- 完成通知 ----------- |
  |                               |
开始 Decode                       |
```

这里不是 Decode 主动调用一次 `recv`。Decode 先公布目标地址，Prefill 再通过 Mooncake 执行单向写，把 KV 推过去。控制面负责交换元数据和完成状态，数据面负责真正搬字节。

经典 Mooncake Transfer Engine（TE）已经能够承担这项工作。TENT 吸引我们的地方，则是它提供了更适合复杂服务场景的调度能力：

- 按请求选择传输方式；
- 根据网卡积压和实测带宽进行多网卡调度；
- 给请求标记 intent 和 priority；
- 配合不同 QP pool，隔离前台与后台流量；
- 在同机和跨机场景中分别使用 NVLink 与 RDMA。

对于 PD 来说，这些能力很有吸引力：前台 KV 传输可能和预取、存储写回等流量共享网卡，同机 P/D 又未必需要绕到网卡上。

但接入的前提是不打乱现有系统。我们不希望为 TENT 再写一套 PD connector，也不希望改变默认用户的行为。

### 接入设计：替换传输引擎，不重写 PD

### 1 先抽出一层很小的公共接口

我们在 SGLang 的 device communicator 层引入了 `KVTransferEngine`，让经典 TE 和 TENT 实现同一套接口：

```text
SGLang PD / Encoder Disaggregation
                |
        KVTransferEngine
          |           |
   classic TE        TENT
 mooncake.engine   native tent module
          |           |
          +----- 统一注册、批量写、状态语义 -----+
```

引擎通过环境变量选择：

```bash
# 默认仍然是经典 TE
export SGLANG_MOONCAKE_TRANSFER_ENGINE=te

# 显式启用 TENT
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent
```

也就是说，**TENT 是 opt-in，经典 TE 仍是默认后端**。上层 PD 逻辑继续处理请求队列、KV 布局、CUDA event、目标 rank 和完成通知，不需要关心底层换成了哪个引擎。

对于依赖经典 TE 内部对象的 Elastic EP、expert backup 等路径，则直接明确报错，而不是悄悄回退到另一个实现。

### 2 复用现有 P/D 握手协议

TENT 初始化后使用 P2P metadata，RPC port 由引擎自动分配。我们把它的 session 表示为：

```text
hostname:rpc_port
```

这与经典 TE 的 session ID 格式一致。因此，Decode 和 Prefill 之间已有的 bootstrap 交换基本不需要改动。

SGLang 负责生成一份 TENT JSON 配置，其中包含：

- P2P metadata 和 RPC 地址；
- RDMA、NVLink 或 TCP 的启用状态；
- 可选的 RDMA 网卡白名单；
- 按 GPU ID 分配的 metrics 端口；
- 日志级别等运行参数。

用户还可以通过下面的环境变量做递归覆盖：

```bash
export SGLANG_TENT_CONFIG_OVERRIDE='{
  "transports": {
    "rdma": {
      "numa_penalties": [1.0, 2.0, 10.0]
    }
  }
}'
```

这里采用 deep merge，而不是用整份用户配置替换默认配置，避免为了改一个字段而复制所有传输参数。

### 3 同机 NVLink，跨机 RDMA

接入初版为了控制变量，只启用了 RDMA。后续我们把传输选择调整为：

- 同机 GPU peer 可以使用 NVLink；
- 跨机 peer 使用 RDMA；
- 强制 TCP 时关闭 RDMA 和 NVLink；
- 不在 SGLang 层提供 RDMA 失败后自动降级 TCP 的隐式 fallback。

这样，同机 P/D 不再为了“统一走 Mooncake”而白白占用 NIC。

在我们的同机 GPU0 → GPU4 引擎测试中，256 KiB block 的结果为：

| 路径 | 带宽 | NIC 流量 | 数据校验 |
| --- | --- | --- | --- |
| RDMA | 46.2 GB/s | 等于 payload | 逐字节一致 |
| NVLink | 198.9 GB/s | 0 | 逐字节一致 |

在 Qwen3-8B、单机 4P4D、8K 顺序请求中，单次 KV 传输从 26.8 ms 降到 3.9 ms，但平均 TTFT 只从 1034.6 ms 降到 1010.7 ms，约 2.3%。

原因仍然是：这套负载里，Prefill 计算才是 TTFT 的主要组成部分。

### 4 批量提交，也要考虑 Python 和 GIL

PD connector 会把 KV 地址整理成连续的源地址、目标地址和长度，再调用统一的批量写接口。TENT Python wrapper 内部又按 128 个 request 分块，使用两个提交线程。

为什么不是线程越多越好？

因为虽然 native `submit_transfer` 会释放 GIL，但 Python 侧仍要构造 request 对象、维护 batch 状态并轮询结果。更多线程会与 SGLang scheduler 竞争 CPU 和 GIL。在我们的高并发测试中，增加提交线程后，传输耗时没有继续改善，TTFT 反而变差，所以最终保留了两个提交线程。

可靠性方面，还补齐了几项接入必须具备的语义：

- 超时、失败和提交异常时，取消并释放已经提交的 batch；
- 同一个 peer 的在途传输共享带引用计数的 segment handle；
- 传输失败后把 peer segment 标记为失效，最后一个使用者退出后再关闭；
- 下一次传输或 probe 重新解析 peer，从而支持对端重启；
- 保留经典接口的错误语义：返回失败不代表目标端一定没有写入任何字节。

这些细节不如带宽数字显眼，却决定了新后端能不能真正用于长期运行的 PD 服务。

### 第一阶段结果：传输变快，不等于 TTFT 变快

第一阶段的硬件环境是单机 8×H20、4×400G CX7 RoCE NIC。我们用 Qwen3-8B 做了 4P4D 测试，并通过额外进程打满部分网卡，模拟 noisy neighbor。

部分 KV 传输结果如下：

| 场景 | 经典 TE | TENT |
| --- | --- | --- |
| 8K、并发 1、NIC 空闲 | 7.7 ms | 7.3 ms |
| 8K、并发 1、NIC 拥塞 | 14.4 ms | 8.5 ms |
| 32K、并发 1、NIC 空闲 | 41.5 ms | 20.4 ms |
| 32K、并发 1、NIC 拥塞 | 60.2 ms | 33.3 ms |

在这组测试里，拥塞下的 KV 传输耗时下降约 40%–45%。但 TTFT 没有按相同比例改善，因为 KV 传输只占整套请求延迟的一小部分。

我们也保留了一个负面结果：单网卡、空闲、32 KiB 随机 block 的传输测试中，经典 TE 为 30.9 GB/s，TENT 为 22.1 GB/s，回退约 28%。性能分析指向 Python request 构造和提交成本，而不是链路带宽。

所以接入 TENT 的结论不是“所有场景更快”，而是：

> 它提供了更丰富的传输调度能力，并在部分拥塞场景中体现出价值；与此同时，小 block 的提交成本、端到端瓶颈位置和工程语义都需要单独验证。

### 新的问题：多网卡调度把流量送到了错误的拓扑层

真正推动第二次优化的，是一个更底层的 3:1 GPU incast 实验。

测试机有 4 张 CX7，每张网卡与两张 GPU 位于同一个 PIX 拓扑域：

```text
GPU 0 / 1  <-->  mlx5_1
GPU 2 / 3  <-->  mlx5_2
GPU 4 / 5  <-->  mlx5_3
GPU 6 / 7  <-->  mlx5_4
```

目标内存位于 GPU4。三个发送端分别位于 GPU0、GPU2 和 GPU6，同时向 GPU4 做 RDMA write。

直觉上，接收端应该始终使用 `mlx5_3`，因为它是离 GPU4 最近的网卡。但实际默认 rail mapping 下：

- GPU0 的流量进入 `mlx5_3`，符合预期；
- GPU2 和 GPU6 的流量却进入 `mlx5_4`，它并不在 GPU4 的 PIX 域。

对于 GPU 显存而言，远端网卡不是“多走一点线”那么简单。接收网卡与目标 GPU 不在合适的 PCIe 局部域时，数据需要经过更长的 PCIe/Root Complex 路径。接收侧无法按线速消化时，压力会向上游传播，最终表现为 PFC pause、部分发送端被饿死，以及尾延迟升高。

这里还要区分发送端和接收端两个问题。

### 发送端：只发生在 smart scheduling

smart scheduling 会给不同拓扑层的网卡打分，简化后可以写成：

```text
score ≈ (inflight_bytes + slice_bytes) / EWMA_bandwidth × tier_penalty
```

默认 tier penalty 为 `{1, 5, 10}`。较远网卡的分数更差，但并不是零分，因此多 slice 传输仍可能把一部分流量喷到较远层；周期性探测也会在候选集合中轮转。

在一个两张空闲网卡、带宽相同、penalty 分别为 1 和 10 的简化例子里，较远网卡仍可能分到约十一分之一的 slice。

默认 round-robin 的发送端没有这个跨层喷洒问题：它本来就会在第一个有合格网卡的 tier 内轮转。

### 接收端：两种调度模式都可能发生

接收端原来会保留 rail mapping 给出的远端网卡，只要它出现在目标 buffer 的任意拓扑层中。这意味着，即使发送端本地选择完全正确，对端仍可能把数据接进一张离目标 GPU 更远的网卡。

因此，只修改 smart scoring 并不能解决问题。

### 优化设计：closest_tier_only

我们给 Mooncake TENT 增加了一个明确的策略开关：

```json
{
  "transports": {
    "rdma": {
      "closest_tier_only": true
    }
  }
}
```

Mooncake 侧默认值为 `false`，避免改变现有用户的默认行为；SGLang 侧的改动则在生成 TENT 配置时默认打开它，同时保留 `SGLANG_TENT_CONFIG_OVERRIDE` 覆盖能力。

它的语义不是“永远绑定 rank 0”，也不是“强制只用一张网卡”，而是：

1. **发送端**：smart scheduling 只在最近的、存在合格网卡的 tier 中构造候选集合；同层仍可根据负载和带宽做多网卡均衡。
2. **接收端**：rail mapping 给出的网卡，只有位于目标 buffer 最近的非空 tier 时才保留；否则从该 tier 重新选择。
3. **选择时允许逐层降级**：如果最近层没有可用、未被 mask 且满足 NUMA 约束的本地网卡，发送端可以继续尝试下一层。
4. **故障切换保持原语义**：rail 出错后的 fallback 仍会尝试不同 tier 的源/目的网卡组合。
5. **显式亲和策略优先**：通过 `dest_device_affinity` 固定的同名远端网卡不被这条规则改写。

所以，更准确的理解是：**正常路径优先保持拓扑局部性，但保留明确的降级和故障恢复出口。**

实现上，发送端增加了候选 tier 边界计算；接收端在正常 rail 选择处停止向更远层搜索。同时加入单元测试，覆盖 smart 模式下负载增加和周期探测时仍留在最近层，以及最近层网卡被 mask 或不可用后的逐层降级。

### incast A/B：总带宽不是唯一答案

测试参数为：GPU 到 GPU RDMA write、64 KiB block、batch 32、4 线程、每组 10 秒。目标固定在 GPU4，1:1 分别从 GPU0、GPU2、GPU6 发起，3:1 则三者同时发送。所有组合使用同一份代码，仅改变调度配置。

| 调度模式 | closest_tier_only | 1:1 带宽 | 3:1 聚合带宽（GPU0 / GPU2 / GPU6） | 3:1 P99 | PFC pause frames |
| --- | --- | --- | --- | --- | --- |
| round-robin（默认） | false | 21.9–48.8 GB/s | 52.4（35.0 / 8.0 / 9.3）GB/s | 258–2913 μs | 161667 |
| round-robin（默认） | true | 48.7–48.8 GB/s | 48.7（16.3 / 16.4 / 16.1）GB/s | 546–553 μs | 0 |
| smart | false | 26.0–32.6 GB/s | 35.3（12.5 / 12.2 / 10.7）GB/s | 1163–1269 μs | 12452 |
| smart | true | 48.8 GB/s | 48.7（16.2 / 16.3 / 16.2）GB/s | 537–544 μs | 0 |

这张表有三个值得单独说的结论。

**第一，smart 模式的收益很直接。** 3:1 聚合带宽从 35.3 提升到 48.7 GB/s，约增加 38%；1:1 也摆脱了 26–33 GB/s 的非局部路径。

**第二，默认 round-robin 的聚合带宽确实下降了一点。** 52.4 降到 48.7 GB/s，不是数据写反了。关闭开关时，两张接收网卡共同承担了流量，所以聚合值可以略微超过单张 400G 网卡的有效线速；打开开关后，流量被有意收敛到 GPU4 的最近网卡，48.7 GB/s 已接近这张网卡的实测上限。

**第三，52.4 GB/s 掩盖了严重的公平性和网络健康问题。** 关闭开关时，GPU0 一路拿到 35.0 GB/s，而 GPU2、GPU6 只有 8.0 和 9.3 GB/s，最高 P99 接近 2.9 ms，并出现 161667 个 PFC pause frame。打开开关后，三个发送端近似均分带宽，P99 收敛到约 0.55 ms，测试中没有观察到 PFC。

因此，这次优化最准确的标题不是“把所有场景的聚合带宽提到最高”，而是：

> 恢复正常的拓扑局部性，消除本次 incast 中的 PFC、发送端饥饿和异常尾延迟。

### 端到端验证：默认映射已经正确时，它应该是一个 no-op

最后，我们又在 Qwen3-32B、4P4D、TP4 上做了 SGLang PD A/B：

- Prefill 使用 GPU0–3；
- Decode 使用 GPU4–7；
- KV 通过 TENT RDMA 传输，关闭 NVLink；
- 使用默认 round-robin；
- prompt 约 8K token；
- 统计先运行 8 个并发 1 请求，再运行 32 个并发 8 请求。

| closest_tier_only | PFC pause frames | CNPs sent | TTFT p50，并发 1 | TTFT p50，并发 8 |
| --- | --- | --- | --- | --- |
| false | 0 | 0 | 1186 ms | 9020 ms |
| true | 0 | 0 | 1185 ms | 9034 ms |

这组结果几乎不变，而且这是合理结果。

在该 P/D 布局里，rank `i` 向 rank `i+4` 发送，原有 rail mapping 已经把两端 PIX 网卡正确配对，开关没有路由需要修正。与此同时，KV 平均速率约 1.8 GiB/s，远低于网卡容量，TTFT 仍主要受 Prefill 计算限制。

所以这组实验不能用来宣称“优化降低了 TTFT”。它验证的是另一件同样重要的事：**在默认选择已经正确的部署中，这轮测试没有观察到新策略引入的额外代价。**

### 如何复现和使用

安装支持 TENT 的 Mooncake，或从源码启用 TENT 构建后，可以在 SGLang 中选择：

```bash
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent
```

SGLang 改动默认在 RDMA 配置中启用 `closest_tier_only`。如需关闭并做 A/B：

```bash
export SGLANG_TENT_CONFIG_OVERRIDE='{
  "transports": {
    "rdma": {
      "closest_tier_only": false
    }
  }
}'
```

直接使用 Mooncake TENT 时，可以通过 `MC_TENT_CONF` 开启：

```bash
export MC_TENT_CONF='{
  "transports": {
    "rdma": {
      "closest_tier_only": true
    }
  }
}'
```

如果要同时验证 smart scheduling 的发送端行为：

```bash
export MC_TENT_CONF='{
  "transports": {
    "rdma": {
      "enable_smart_scheduling": true,
      "closest_tier_only": true
    }
  }
}'
```

做同类验证时，建议不要只看一个总带宽数字，至少同时记录：

- 每条流的带宽和 P99；
- 每张 NIC 的收发字节数，确认实际路径与拓扑预期一致；
- `ethtool` 中的 PFC pause counter；
- NIC 的 CNP/ECN counter；
- 端到端 TTFT、TPOT 和吞吐量。

CNP/ECN 活动可以是 DCQCN 正常拥塞控制的一部分，不能单独当成故障；PFC、流间公平性、实际 NIC 路径和应用指标需要结合起来判断。

### 这次工作的几点体会

**1. 接入一个新引擎，首先要把语义接对。** 地址注册、握手格式、超时、取消、peer 生命周期和失败恢复，比一开始的带宽数字更决定工作量和最终质量。

**2. 传输收益必须放回端到端链路里衡量。** KV 传输降低几毫秒，不一定能带来相同幅度的 TTFT 收益。如果 Prefill 计算占主导，优化数据面也不会改变主要瓶颈。

**3. 负载均衡不能脱离物理拓扑。** 把所有 NIC 放进一个全局候选集合打分，看起来最通用，但 GPU 显存传输对 PCIe 局部性非常敏感。更合理的策略往往是先确定正确的 locality domain，再在其中做负载均衡。

**4. 聚合带宽可能掩盖最坏体验。** 两张接收网卡带来的略高 aggregate，可能同时意味着某条流独占带宽、另外两条流饥饿，以及全网 PFC。公平性、尾延迟和拥塞计数器必须一起看。

**5. 好的优化也应该允许自己是 no-op。** 默认路径已经正确时，不制造差异、不增加开销，本身就是一项重要性质。

回头看，这两步工作分别解决了“怎么把新传输能力接入框架”和“怎么让这些能力尊重真实硬件拓扑”。后者也提醒我们：调度算法越智能，越需要用真实计数器和可复现的 incast 负载去验证，而不能只看调度逻辑本身是否合理。

---

说明：文中数据均来自上述单机、模型和拓扑配置，用于分享问题定位与验证过程，不代表所有硬件、模型和负载下都能获得相同收益。相关 Mooncake 与 SGLang 改动仍在推进上游评审，请以最终合入版本的配置默认值和行为为准。
