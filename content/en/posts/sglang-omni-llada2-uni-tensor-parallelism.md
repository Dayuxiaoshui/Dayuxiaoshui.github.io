---
title: "Engineering Notes: Adding Tensor Parallelism (TP) to LLaDA2-Uni in SGLang-Omni"
date: 2026-08-13T17:28:14+08:00
slug: "sglang-omni-llada2-uni-tensor-parallelism"
summary: "Step-by-step engineering record of splitting LLaDA2-Uni across GPUs in SGLang-Omni on H200—verifying numerical equivalence, halving VRAM footprint, and diagnosing 1,886 all-reduce / 46 all-gather communication bottlenecks."
tags: ["SGLang-Omni", "Tensor Parallelism", "LLaDA2-Uni", "MoE"]
categories: ["Multimodal & Speech Runtime"]
math: false
ShowToc: true
TocOpen: false
---

> **Language Note**: This technical post is currently written in **Chinese** (originally published on [Zhihu Column](https://zhuanlan.zhihu.com/p/2071285882645222065)). An English summary is provided below, followed by the full Chinese engineering write-up, benchmarks, and code snippets.
>
> **Executive Summary**: Step-by-step engineering record of splitting LLaDA2-Uni across GPUs in SGLang-Omni on H200—verifying numerical equivalence, halving VRAM footprint, and diagnosing 1,886 all-reduce / 46 all-gather communication bottlenecks.

---

最近在 sglang-omni 里给 LLaDA2-Uni 做 Tensor Parallel（TP）适配(虽然貌似和别人做的冲突了，不过也记录一下)。这个过程没有一开始就奔着“把吞吐跑到最高”去，更多是先回答几个朴素的问题：模型能不能稳定拆到两张卡上？拆开以后结果是否一致？如果变慢，慢在哪里？

这篇记录一下整个探索过程。里面的数字来自本地 LLaDA2-Uni 模型和 NVIDIA H200 实测，不是官方 benchmark。官方项目入口是：

[https://github.com/inclusionAI/LLaDA2.0-Uni](https://github.com/inclusionAI/LLaDA2.0-Uni)

### 先把模型看清楚

拿到模型后，第一件事不是改启动参数，而是读 `config.json`。这份配置里有几个数字很关键：

| 项目 | 数值 |
| --- | --- |
| hidden_size | 2048 |
| num_hidden_layers | 20 |
| first_k_dense_replace | 1 |
| num_attention_heads | 16 |
| num_key_value_heads | 4 |
| head_dim | 128 |
| num_experts | 256 |
| num_experts_per_tok | 8 |
| num_shared_experts | 1 |
| intermediate_size | 5120 |
| moe_intermediate_size | 512 |

它不是一个普通的 dense Transformer：第 0 层使用 dense FFN，后面 19 层使用 MoE；每个 token 从 256 个 routed experts 里选 8 个，同时还有一个 shared expert。

这里最容易产生一个误会：后面 profiling 里出现的“41”，不是说模型有 41 层，也不是说模型执行了 41 层网络。它指的是：

> 一次完整 forward，大约会出现 41 次 tensor-parallel all-reduce。

这个数字后来成了我们定位性能问题的入口。

### 为什么先放下 FP8

最初同时考虑了 TP、EP 和 FP8。FP8 看起来很诱人：模型权重和激活的显存压力都可能下降，H200 也有对应硬件支持。

但真正开始实验后，FP8 很快遇到几个现实问题：

- H200 上对应的 Triton MoE kernel config 不完整，需要额外 autotune。
- gate/up 和 down 的 kernel 配置需要分别验证。
- 延迟、吞吐和显存收益并不总是同方向变化。
- 一旦把量化、MoE kernel、TP 通信同时改动，很难知道收益到底来自哪里。

所以先把 FP8 放到后面，优先完成 TP。原因很简单：先让模型正确地跨 GPU 工作，再讨论量化是否值得成为默认性能选项。

### 第一轮 TP：先解决“每个 rank 到底在做什么”

LLaDA2-Uni 的 thinker 是一个 dLLM stage，不是普通的 autoregressive decode stage。Omni 的 pipeline 又会把 stage 拆成独立进程，因此 TP 不能只在模型层里设置 `tp_size=2`。

我们需要同时处理几层事情：

- pipeline 配置要允许 thinker stage 使用 TP。
- leader 必须把请求工作复制给 follower。
- 每个 rank 要拿到自己的 `tp_rank`、`tp_size` 和 NCCL port。
- dLLM scheduler 的每一轮工作都要保持 TP rank 同步。
- MoE 的局部结果不能在错误的地方重复 all-reduce。

最终的代码改动集中在四个地方：

1. LLaDA2-Uni 增加 text-only 的 `preprocessing -> thinker -> decode` pipeline。
2. thinker factory 接收 TP 运行时参数，并把它传给 SGLang scheduler。
3. dLLM scheduler 声明需要 TP work fanout，让 leader 把请求工作发给 follower。
4. routed experts 和 shared expert 都使用 `reduce_results=False`，两者相加后统一执行一次 TP all-reduce。

MoE 这一点非常重要。假设每个 rank 都先把 routed expert 结果规约一次，shared expert 又规约一次，最后再做一次总规约，结果要么重复计算，要么直接把通信量放大。正确做法是先在 rank 内合并局部结果，最后只做一次统一规约。这和上游 SGLang 的 LLaDA2 实现保持一致。

### “41”到底是怎么来的

有了第一版 TP 代码后，我们在 H200 上抓了一次完整 trace。一个 16-token 请求出现了：

```text
1886 all-reduce calls
46 all-gather calls
```

把 `1886` 除以 `46`，正好得到：

```text
1886 / 46 = 41
```

这说明一次完整 forward 里大约有 41 次 all-reduce。

再回到模型结构，数字就对上了：

- embedding：1 次
- 20 层 attention 的 RowParallel 输出：20 次
- 第 0 层 dense FFN 的 RowParallel 输出：1 次
- 后 19 层 MoE 的统一 post-experts all-reduce：19 次

合计：

```text
1 + 20 + 1 + 19 = 41
```

这个推导很有用，因为它告诉我们瓶颈不是某一个特别慢的 MoE kernel，而是每个 diffusion forward 都要重复经过一串小计算和 collective。MoE 本身在 trace 里大约只占 50 ms 左右，真正让 TP 变得不划算的是通信次数和 kernel launch 数量。

### 为什么 16 个 token 会突然变慢

第一次看到 46 个 diffusion round 时，我们曾经怀疑是不是 forward 被重复执行，或者 TP follower 没有正确同步。

后来把 dLLM scheduler、`LowConfidence` 算法和 block scheduling 读了一遍，又做了 token 边界实验，原因变得清楚了。

默认 `block_size=32`。测试请求的 prompt 长度是 17，所以第一个生成 block 实际只剩 15 个位置：

```text
32 - 17 = 15
```

当 `max_tokens=15` 时，一个 block 就够了；当 `max_tokens=16` 时，必须再开第二个完整 block。于是延迟出现明显跳变：

| 配置 | 15 token | 16 token |
| --- | --- | --- |
| TP=1，block32 | 约 0.46 s | 约 1.20 s |
| TP=1，block16 | 约 0.53 s | 约 1.06 s |
| TP=2，block32 | 约 0.57-0.68 s | 约 1.74-1.77 s |

所以“46 次”不是 TP 把同一次工作重复了 46 遍，而是 FDFO 模式每轮推进一次，再加上请求跨过了第二个 diffusion block。

### 相近的卡有没有用

我们比较了两组 H200：GPU0/6 和 GPU4/5。GPU4/5 同属 NUMA1，GPU0/6 则跨 NUMA。两组卡都有 NVLink，但 CPU 到达 collective 的时序不同。

同 NUMA 的 GPU4/5 确实更好：

- collective 到达偏差大约从 `0.305 ms` 降到 `0.144 ms`。
- kernel span 大约减少 30 ms。

但端到端延迟没有出现数量级变化。这说明问题不在 NVLink 带宽本身，而在于每个 forward 有太多小 collective，rank 之间还存在 launch 到达抖动。换一对“更近”的卡，只能改善一部分等待，不能改变整体结构。

### hidden size=2048 带来的特殊性

LLaDA2-Uni 的 `hidden_size=2048` 对 TP 很关键。

TP 的收益通常来自两件事：把权重和计算拆开，以及让单卡装下更大的模型。但 hidden size 越小，单个矩阵乘的计算粒度也越小。这个模型虽然有 256 个专家，但每个 expert 的 `moe_intermediate_size` 只有 512；单请求场景下，每轮参与计算的 token 又很少。

结果就是：

- TP=2 可以明显降低单卡权重显存。
- 但每层计算拆开以后，all-reduce 和 kernel launch 的固定成本变得相对突出。
- 单请求延迟不但没有下降，反而从 TP=1 的约 1.20 s 增加到 TP=2 的约 1.74-1.77 s。

换句话说，2048 hidden size 让这个模型呈现出一种很典型的特征：

> TP 更像容量扩展方案，而不是单请求加速方案。

这不是说 TP 没有价值。对于显存紧张、需要更长上下文或需要同时承载多请求的场景，TP 仍然有意义。只是不能只看“模型被拆到两张卡上了”，就默认吞吐一定会提高。

### block16 值不值得做默认配置

我们还试了把 dLLM block 从 32 改成 16。结果是：

- 输出正常。
- 单块请求的延迟变化不大，甚至略慢。
- 跨块请求的延迟有一定下降。
- block 边界的跳变仍然存在，只是位置变了。

这说明 block16 是一个有价值的实验参数，但它改变了扩散调度的基本粒度，不能只凭一组短请求就改成默认值。要成为默认配置，还需要 task-level accuracy、不同输出长度和并发场景的完整评估。

### 最终落点

这次适配最后没有停在“TP=2 能启动”这一步，而是把几个容易混淆的问题分开了：

- TP correctness：已经跑通，TP=1/TP=2 的确定性输出一致。
- MoE reduction：已经按上游语义统一为一次 post-experts all-reduce。
- custom all-reduce：当前多进程设备映射不满足 symmetric-memory 条件，因此保持禁用。
- 单请求性能：TP=2 当前不占优，主要收益是显存。
- 41 次 collective：不是 41 层，而是一次完整 forward 的通信结构。
- 46 个 diffusion round：主要由 FDFO 和 block 边界共同解释，不是简单的 TP 重复执行。

这类模型适配最有价值的部分，往往不是最后那几行 `tp_size=2`，而是把 profiler 里的一个数字，反推回模型结构、scheduler 行为和硬件拓扑。数字对上之后，很多看起来奇怪的现象就不奇怪了。
