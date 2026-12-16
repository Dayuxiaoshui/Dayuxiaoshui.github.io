---
title: "Kernel Fusion Study on Fun-ASR Audio Encoder in SGLang-Omni"
date: 2026-08-04T18:53:45+08:00
slug: "sglang-omni-fun-asr-audio-encoder-fusion"
summary: "Exploring Triton kernel fusion and torch.compile optimization opportunities on the Fun-ASR audio encoder in SGLang-Omni—from profiling operator overhead to validating minimal landing points on real workloads."
tags: ["SGLang-Omni", "ASR", "Triton", "Kernel Fusion", "torch.compile"]
categories: ["Multimodal & Speech Runtime"]
math: false
ShowToc: true
TocOpen: false
---

> **Language Note**: This technical post is currently written in **Chinese** (originally published on [Zhihu Column](https://zhuanlan.zhihu.com/p/2068043524025718300)). An English summary is provided below, followed by the full Chinese engineering write-up, benchmarks, and code snippets.
>
> **Executive Summary**: Exploring Triton kernel fusion and torch.compile optimization opportunities on the Fun-ASR audio encoder in SGLang-Omni—from profiling operator overhead to validating minimal landing points on real workloads.

---

## Fun-ASR Audio Encoder Fuse 研究记录

在开始之前也很感谢 [@Chayenne Zhao](https://www.zhihu.com/people/0e4e351e33e0be0d692d34fb6fe1b601) 佬提供的社区卡资源，让我有机会参与到sglang-omni中建设中

在这里我们主要记录了一下对 Fun-ASR audio encoder 从提出 Triton fuse 问题，到完成真实模型 验证、确定最小代码落点的完整探索过程。目前来说是持续更新的研究记录，不是 已经合入的实现说明。当前生产代码没有因为本文中的实验而修改。

英文 issue 见：[[Feature] Validate Inductor/Triton Compilation for the Fun-ASR Audio Encoder · Issue #1259 · sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni/issues/1259)

### 1. 问题起点

最初的问题是：Fun-ASR 的 audio encoder 是否可以通过 Triton fuse 提升效率， 以及是否值得为它增加手写 Triton kernel。（感谢 sglang-omni 研讨班群友的提出的问题）

对于优化来说，需要先区分两类优化：

- 算法或大型算子替换，例如替换 GEMM、SDPA、depthwise convolution；
- 小算子和中间张量的融合，例如 LayerNorm、residual、activation、mask 和 Q/K/V 权重拼接。

如果瓶颈主要是 GEMM 或 attention，手写 Triton 通常不会优于现有专用实现。 如果瓶颈是大量小 kernel launch 和重复的中间张量分配，应该优先确认 PyTorch Inductor 是否已经能够自动生成 Triton 融合 kernel。

因此研究顺序确定为：

1. 阅读 encoder 实现和已有 compile 路径；
2. 在真实 H200 上建立 eager/compiled 基线；
3. 用 profiler 分辨仍然独立存在的热点；
4. 用真实权重和真实语音验证质量；
5. 只有在收益明确且边界可控时，才准备生产代码。

### 2. 代码结构检查

Fun-ASR audio path 主要由两部分构成：

- SANM audio encoder：50 个普通 encoder block，加上 20 个 timestamp prediction block；
- multimodal adaptor：把 encoder 输出映射到语言模型 hidden size。

每个 attention block 当前保留独立的 `q_proj`、`k_proj`、`v_proj` 参数，原因是 checkpoint 使用这些独立参数名。运行时已经把三个权重通过 `torch.cat` 组成一个 QKV 权重，再执行一次 `F.linear`，因此当前实现已经有 一次 GEMM 级别的 QKV 融合：

```text
q_weight, k_weight, v_weight
        │
        └── torch.cat
                │
                └── F.linear(x, packed_weight)
                        │
                        └── chunk -> q, k, v
```

attention 计算使用 PyTorch SDPA，FSMN 使用 depthwise convolution。 这些大型算子已经由 PyTorch/SGLang 提供高性能实现，不是第一批手写 Triton 的目标。

### 3. 第一轮基线：确认 compile 是否已经有效

对于使用 H200、bf16 和真实 Fun-ASR-Nano-2512-hf 权重来说，我们应当先只测 audio encoder 和 adaptor，而不是把 tokenizer、调度和语言模型 decode 混入 encoder 微基准。

测试环境如下：

- GPU：NVIDIA H200；
- PyTorch：2.11.0+cu130；
- Triton：3.6.0；
- checkpoint：`FunAudioLLM/Fun-ASR-Nano-2512-hf`；
- 使用的快照：`e296c62e32a328b1d649a8f02701ac54c2fac9f0`；
- dtype：bfloat16。

encoder-only 结果：

| 场景 | Eager | torch.compile(dynamic=True) | 加速 |
| --- | --- | --- | --- |
| B=1, T=77，无 mask | 约 18.95 ms | 约 13.84 ms | 1.37x |
| B=8, T=77，有 padding mask | 约 28.48 ms | 约 14.28 ms | 1.99x |

这说明主要收益来自 Inductor 对大量小算子的融合，而不是替换 attention 算法。Profiler 观察到 Inductor 已经融合了以下链路：

- LayerNorm + residual；
- activation + view；
- mask、multiply、add 等 pointwise 操作；
- convolution 周边的部分 pointwise 操作。

剩余时间主要在 GEMM、SDPA 和 depthwise convolution。它们不适合再用一个 手写 Triton kernel 强行合并。（也算是一个很好的研究点）

### 4. 编译启动成本和默认开关

`dynamic=True` 可以减少不同音频长度造成的重复编译，但仍需要覆盖不同的 batch/mask 分支。当前 warmup 覆盖：

- B=1、无 mask；
- B=1、有 mask；
- B>=2、有 mask。

实验中的启动成本：

- 单个新 signature 编译大约 42–54 秒；
- cold Inductor cache 的完整服务启动约 359 秒；
- warm Inductor cache 的完整服务启动约 144–155 秒；
- eager 服务启动约 18–22 秒。

所以 `enable_encoder_torch_compile` 仍应保持 opt-in。它适合长时间运行的 常驻服务，不适合频繁启动的短进程。

### 5. 从随机权重转向真实模型

在早期实验我们使用随机权重来确认 kernel 形状和调度成本，随后发现本地旧快照使用 旧参数命名，不能直接与当前实现混用。于是最终决定复用最新缓存的真实 FunAudioLLM/Fun-ASR-Nano-2512-hf 快照，只加载 audio encoder 和 adaptor， 避免重复加载完整语言模型。

随后又用完整 SGLang 服务加载真实 checkpoint，完成 CUDA graph capture，并发送 真实音频请求。HTTP smoke request 返回：

```text
How many cars are there in the picture?
```

这一步确认 compile 和后续 fuse 研究不是只对随机小模型有效。

### 6. 日志 review：哪些改动被撤回（一个思考点）

研究中途曾经进行过一次日志清理 review，发现了以下噪声来源：

- 每个请求输出 prompt、参数、token IDs 和转写文本的 DEBUG；
- encoder 周期性打印完整 stats；
- batch 自动降级时输出完整 traceback。

这些改动曾经被临时实现并通过相关测试，但后来决定撤回生产代码改动。原因 是诊断信息不应简单删除，而应该继续研究分级、限频、脱敏和 metrics 化。

当前事实是：

- Fun-ASR 生产代码和测试代码已经恢复；
- 日志清理不会作为本轮 fuse 实现的一部分；
- 研究文档保留这段历史，避免把已撤回的改动误认为当前行为。

### 7. 端到端质量与吞吐 A/B

对于端到端比较使用 SeedTTS EN/ZH 语料。采取的关键方法是关闭 pre-LM encoder cache：

```text
pre_lm_cache_max_entries: 0
pre_lm_cache_size_bytes: 0
```

如果保留默认 4096 条 cache，warmup 中已经生成的 audio embedding 会被计时 阶段复用，测试到的只是服务排队和语言模型路径，而不能评价 encoder compile。

完整语料结果：

| 数据集 | 并发 | Eager | Compiled | 吞吐变化 | WER |
| --- | --- | --- | --- | --- | --- |
| EN，1088 条 | 1 | 12.72 req/s | 13.62 req/s | +7.0% | 0.0171 -> 0.0173 |
| EN，1088 条 | 32 | 50.65 req/s | 60.52 req/s | +19.5% | 0.0171 -> 0.0173 |
| ZH，2020 条 | 1 | 13.37 req/s | 14.45 req/s | +8.1% | 0.0138 -> 0.0139 |
| ZH，2020 条 | 32 | 58.10 req/s | 70.32 req/s | +21.0% | 0.0138 -> 0.0139 |

所有请求成功，warmup 后没有观察到 Dynamo recompile、graph break 或 encoder failure。

逐样本检查表明差异很少，但不能称为 bitwise identical：

- EN：1088 条中 14 条 raw transcript 不同，2 条 normalized transcript 不同， 1 条 WER 变差；
- ZH：2020 条中 20 条 raw transcript 不同，10 条 normalized transcript 不同， 4 条变差、6 条变好。

因此 compile 当前可以作为性能选项，但还没有足够证据默认开启。

### 8. 最终找到真正值得优化的 fuse 缺口

Profiler 显示，Inductor 仍然为每个 attention block 发射独立的 QKV weight `cat`。它不是一个值得重新手写 Triton 的复杂数学 kernel，而是每次请求都在 重复做相同的权重拼接：

```text
每次 forward：
    cat(q_proj.weight, k_proj.weight, v_proj.weight)
    cat(q_proj.bias, k_proj.bias, v_proj.bias)
    addmm / linear
```

因此最直接的优化不是手写 `cat` Triton，而是把权重拼接从请求路径移动到 load-time。

### 8.1 Derived packed buffer

第一种方案决定保留独立 Q/K/V 参数，另外创建 non-persistent packed buffer：

- checkpoint/state dict 继续使用原来的 Q/K/V key；
- inference 直接使用 packed buffer；
- 权重更新后通过 `copy_` 原地刷新 packed buffer；
- buffer pointer 不变，避免已编译 graph 重新编译。

真实模型测量：

- 72 个 attention 模块；
- packed 权重和 bias 约 119.36 MiB；
- refresh median 约 1.04 ms，p95 约 1.28 ms；
- eager 约提升 7%；
- compiled 约提升 10%。

这个方案实现虽然比较简单，但会占用第二份 QKV 存储，并且每个支持的权重更新路径 都必须触发 refresh。

### 8.2 Shared-storage packed layout

第二种方案则是让 Q/K/V Parameter 成为同一个连续 allocation 的三个 view：

```text
packed allocation
├── q_proj.weight view
├── k_proj.weight view
└── v_proj.weight view
```

inference 直接消费 packed storage；grad-enabled forward 继续走原有动态 `torch.cat`，确保 Q/K/V 仍然有梯度。

真实模型结果：

- 额外 allocation 约 2 MiB，而不是再占用 119.36 MiB；
- eager 输出与原 eager 输出完全一致；
- compiled B=1 约 11.7 ms；
- compiled B=8 约 12.4 ms；
- 对 Q 参数执行原地 `copy_` 后，compiled 输出立即变化；
- 将原权重写回后 `max_abs=0`；
- Dynamo frame 数量没有增加。

这成为当前首选方案，但它的 alias 生命周期需要更多测试。

### 8.3 被否决的 as_strided 方案

在之前曾尝试不注册 packed buffer，只在 projection 内使用 `as_strided` 从 Q view 构造 完整 QKV view。结果：

- `Parameter.as_strided()` 会触发 Dynamo 不可追踪和 recompile-limit warning；
- 改成函数式 `torch.as_strided` 后 warning 消失，但 compiled 延迟仍约 34.3⁄39.5 ms；
- 远差于预分配 packed buffer 的约 11.7⁄12.4 ms。

因此生产候选必须让 compiled graph 直接看到稳定的 packed buffer，不能每次 forward 动态重建 storage view。

### 9. loader、state dict 和 IPC 验证

### 9.1 state dict

实验确认：

- Q/K/V 原参数名和 shape 保持不变；
- packed buffer 使用 non-persistent，不出现在 `state_dict`；
- `safetensors.save_file(model.state_dict())` 可以工作；
- `safetensors.save_model(model)` 目前会因为共享 allocation 没有完整 persistent key 而拒绝。

SGLang 当前权重加载和 IPC manifest 使用 parameter/state-dict 迭代路径， 但如果未来切换到 `save_model`，需要显式增加导出 workaround。

### 9.2 `.to()` 和 deepcopy

普通 `module.to()` 会创建新的 tensor storage，可能拆开 Q/K/V alias。因此 attention module 需要覆盖 `_apply()`，在 device/dtype 转换后重新建立 views。

`copy.deepcopy()` 也可能拆开 alias。当前 Fun-ASR serving path 没有发现 model deepcopy，但仍应通过 focused test 固化这个约束。

### 9.3 真实模型 CUDA IPC

使用真实 checkpoint 的 audio encoder + adaptor 做双进程 leader/follower 探针：

- 72 个 attention 模块全部保持 alias；
- Q/K/V storage offsets 正确；
- follower attach 了 1374 个 tensor；
- leader 将第一层 Q weight 原地改为 9；
- follower 同时观察到 `q_proj.weight=9` 和对应 packed slice=9；
- 两个进程均正常退出。

此外，临时 prototype 注入完整 SGLang Fun-ASR service 后，真实 checkpoint 加载、CUDA graph capture 和 HTTP smoke request 也都成功。

### 10. direct weight update 和 offload 影响

当前 SGLang `load_format=「direct」` 最终调用 `default_weight_loader`，使用 原地 `copy_`，不会替换 `Parameter.data`。小模型验证显示：

- packed pointer 不变；
- Q/K/V alias 不变；
- offsets 不变；
- packed view 立即反映新值。

所以共享 storage 不需要额外的 direct-update refresh hook。

但是，更新时序仍然有独立 correctness 问题，见下一节。

当前 SGLang CPU offloader 只包裹 Qwen decoder 的 `make_layers` 路径，Fun-ASR audio encoder/adaptor 是自己构造 `ModuleList`，目前不会被逐参数 offload 重绑。 如果未来 audio layers 接入 offloader，必须重新审查 alias。

### 11. 在线权重更新的真正 blocker

packed QKV 本身不是在线更新的最大风险，真正风险其实是在 pre-LM encoder service 的生命周期：

- encoder 在独立 worker thread 和 CUDA stream 上运行；
- scheduler 的 `abort_all_requests` 不保证等待已经运行的 encoder batch；
- `retract` 可能保留已经生成的旧 embedding，但 source feature 已经被释放；
- 通用 `flush_cache()` 不清理 encoder CPU `StageOutputCache`；
- cache namespace 没有 live weight generation。

如果在 encoder 正在运行时更新 Q/K/V，可能出现：

```text
旧权重开始 encoder kernel
        │
        ├── 更新线程 copy_ 新权重
        │
        └── 同一个请求得到混合权重结果
```

安全更新必须按顺序完成：

1. 暂停新的 encoder admission；
2. 等待已有 `encode_item()` lease 完成；
3. 向 worker queue 放入 drain marker，并等待 CUDA stream 完成；
4. 更新 source Q/K/V；
5. 清理或递增 pre-LM cache generation；
6. 确认更新失败时服务保持暂停，不带 stale packed state 恢复；
7. 恢复 encoder admission。

在这个 barrier 完成前，Fun-ASR 不应宣称支持安全 online weight update，也 不应让 `retract` 保留旧 audio embedding。

### 12. 当前最小代码方案

当前思考到的生产 patch 边界：

只修改 `sglang_omni/models/fun_asr/sglang_model.py`：

1. 在顶层 `FunAsrNanoForConditionalGeneration` 构造完成 audio tower 和 adaptor 后安装 shared-storage QKV；
2. 对 `MultiHeadedAttentionSANM` 和 `MultiHeadedAttention` 建立 non-persistent packed weight/bias；
3. 保留 Q/K/V Parameter 名称和 loader 入口；
4. inference mode 使用 packed storage，grad mode 使用原有 `torch.cat`；
5. `_apply()` 在 dtype/device 转换后重建 alias；
6. 不修改 LLM、frontend、SDPA、FSMN、scheduler 或 Triton kernel。

共享 storage 必须在 checkpoint load、IPC export/attach 和 CUDA graph capture 之前安装。不能在 `stages.py` 里 compile warmup 之后再重绑参数，否则可能 破坏已导出的 IPC handle。

实验性开关可以先复用 SGLang 现有的 `json_model_override_args`：

```text
server_args_overrides:
  json_model_override_args: 『{「enable_fun_asr_shared_qkv」: true}』
```

这个路径已经通过真实 `ModelConfig` 验证，flag 能到达 `FunAsrNanoConfig`。后续如果确定长期保留，再增加正式的 Fun-ASR YAML 字段， 并补充 config/schema/pipeline tests。

### 13. 影响面矩阵

| 影响面 | 预期行为 | 必须补的保护 |
| --- | --- | --- |
| checkpoint/state dict | 原 Q/K/V key 不变，packed 不持久化 | round-trip test |
| 权重加载 | copy_ 自动更新共享 storage | direct/distributed/load tests |
| IPC | alias 和 offset 在 leader/follower 中一致 | 双进程 test |
| .to() | 转换后重建 view | _apply test |
| autograd | grad mode 保留动态 cat | Q/K/V gradient test |
| compile | pointer 稳定，不因 refresh 触发重编译 | dynamic frame test |
| CUDA graph | graph capture 前完成布局安装 | full service test |
| save_model | 可能不支持共享 allocation | 明确限制或 workaround |
| CPU offload | 当前不覆盖 audio；未来接入需重新审计 | 配置/静态护栏 |
| 其他模型 | 不应影响其他 architecture | registry + regression tests |

### 14. 当前结论

截至当前研究阶段：

- 经过思考研究后不建议手写 GEMM、SDPA、depthwise convolution 或已经被 Inductor 融合的 pointwise Triton kernel；
- `torch.compile(dynamic=True)` 虽然已经带来明确收益，但启动成本和轻微质量差异 使它继续保持 opt-in；
- runtime QKV weight `cat` 是已确认的独立优化点；
- shared-storage packed QKV 比 derived buffer 更省显存，也不需要每次权重更新 后 refresh；
- 真实 checkpoint、真实 H200、真实服务和真实 IPC 探针都支持这个方向；
- 还没有把 prototype 写入生产代码；
- online update barrier、cache generation、`save_model` 限制和 focused tests 仍是落地前工作。
