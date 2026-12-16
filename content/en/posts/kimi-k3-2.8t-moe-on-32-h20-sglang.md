---
title: "Fitting the 2.8T-Parameter Kimi K3 MoE Model onto 32× NVIDIA H20 GPUs with SGLang"
date: 2026-09-13T10:32:09+08:00
slug: "kimi-k3-2.8t-moe-on-32-h20-sglang"
summary: "Byte-budget accounting and nine hard-won production lessons from deploying a 2.8T native MXFP4 MoE model (1,561 GB weights) across four 8×H20 nodes over 200 Gb/s RoCE v2 with SGLang TP8×PP4."
tags: ["SGLang", "MoE", "Kimi", "Performance Tuning", "Distributed Inference"]
categories: ["LLM Inference & Transport"]
math: false
ShowToc: true
TocOpen: false
---

> **Language Note**: This technical post is currently written in **Chinese** (originally published on [Zhihu Column](https://zhuanlan.zhihu.com/p/2082415142860502353)). An English summary is provided below, followed by the full Chinese engineering write-up, benchmarks, and code snippets.
>
> **Executive Summary**: Byte-budget accounting and nine hard-won production lessons from deploying a 2.8T native MXFP4 MoE model (1,561 GB weights) across four 8×H20 nodes over 200 Gb/s RoCE v2 with SGLang TP8×PP4.

---

> 背景：**Kimi K3，2.8T 参数 MoE，原生 MXFP4，权重 1561 GB（磁盘 2.9 TB），跑在 32 张 NVIDIA H20 96 GB 上**——四台 8 卡机，机间是 200 Gb/s RoCE v2，推理框架 SGLang 0.5.19，CUDA 13.0。  
>  最后的生产配置就是一行 `--tp-size 8 --pp-size 4` 加上七八个参数。但从”能跑”到”跑对、跑快”之间，我踩的坑基本没有一个是能从文档里读到的。这九条，每一条都对应一段被浪费掉的时间。  
>  数字都是同一套硬件上实测的，不是估算。

---

### 一、先把字节账算清楚，再决定优化什么——杠杆根本不在 MoE 上

这是我认为最值得分享的一条，因为它**在开工前就能算出来，但绝大多数人（包括我最开始）会直接冲去调 MoE**。

一提 MoE 推理优化，条件反射就是：专家并行、all-to-all 后端、专家负载均衡、EPLB。我最初两天就是这么规划的。

后来我把 decode 阶段每生成一个 token 要读多少字节，按模块拆开算了一遍：

```text
每 token 字节预算 ≈ 116 GB
  ├── ~68 GB   bf16 的注意力投影
  ├── ~24 GB   4-bit 的 routed 专家
  └── 其余     dense FFN / 共享专家 / embedding
```

**注意力占了 68 GB，专家只占 24 GB。**

为什么会这样？两个原因叠一块儿：

1. K3 的量化范围比想象的窄得多。它的 `ignore` 列表里有：`self_attn`、`shared_experts`、dense 层的 `mlp.*_proj`、`lm_head`。也就是说——**注意力全 bf16，共享专家全 bf16，dense FFN 全 bf16，只有 896 个 routed 专家是 MXFP4**。所谓”4-bit 模型”，4-bit 的只有一部分。
2. K3 是 69 层 KDA（线性注意力）+ 24 层 MLA 的混合结构。那 69 层 KDA 的 [q, k, v, g] 四个投影**每个都是 12288 维**，是 hidden（7168）的 1.71 倍。每层约 440M 参数，全网约 30B，**全部 bf16 不量化**。

结论摆在这儿：**优化杠杆在 attention，不在 MoE。**

于是整个优先级翻转了。真正有用的是 `--kv-cache-dtype fp8_e4m3`、attention backend 的选择、以及后面要讲的前缀复用。而 EP 那一整套方案优化的是那 24 GB，就算做到完美，天花板也就在那儿。

**经验**：动手之前，花半小时把 decode 的字节预算按模块拆一遍。这半小时能省掉好几天。而且这个账在 `config.json` 上就能算，不需要跑任何东西。

---

### 二、EP 全家桶被一次 A/B 全部排除——关键是找到”零开销参照系”

这条讲的是**方法**，比结论更有用。

我测了四种拓扑（in=1024 / out=256，看 C=1 到 C=32 的扩展倍数）：

| 拓扑 | C=1 → C=32 扩展倍数 |
| --- | --- |
| TP8 × PP4（不开 EP） | 2.73× |
| TP8 × EP8 × PP4（节点内 EP） | 2.74× |
| TP32 + EP32（跨节点 EP） | 1.76× |
| TP32 flat | 全面更差 |

看第二行：**节点内 EP8 的扩展性和完全不开 EP 一模一样，2.74× vs 2.73×。**

这一个数字就把方向定死了。如果瓶颈是专家路由不均衡，EP8 应该有改善——它没有，一点都没有。而跨节点 EP32 掉到 1.76×，**缺口来自 RoCE 传输本身，不是路由**。

然后是这条里真正的方法论：**TP8×PP4 是一个零 all-to-all 的参照系**。PP 跨机只传流水线 activation，压根没有 a2a。任何 EP 实现，最理想的情况也只是把 a2a 开销降到零，也就是**最多追平 TP8×PP4，不可能超过**。

上限已经在我手里了。所以：

- **DeepEP** —— 不用测，上限就是持平。
- **换其他 a2a backend** —— 同上。
- **EPLB / expert-distribution recorder** —— K3 的 LatentMoE 结构上就接不进去，而且 EP 都排除了。
- **MoonEP** —— 三个独立理由都不行：(a) 它是 NVLink domain 内的方案，这是四个独立 pod；(b) 它不是一个 `moe_a2a_backend` 选项，接不上；© 它和 MXFP4 / Marlin 打包的专家不兼容——K3 的专家权重是打包在 3584 维 latent 空间里的（下面第九条会讲），不是常规 FFN 的形状。

**经验**：在测一堆优化方案之前，先找到那个”该开销为零”的配置当参照系。它给你一个理论上限，然后你可以用一次实验排除掉一整类方案，而不是一个一个试。

---

### 三、`chunked_prefill_size` 是一道悬崖，不是一条斜坡

这条是单项收益最大的，也是最让恼火的——因为它的行为跟”调参”的直觉完全不一样。

前缀能复用多少，公式是：

```text
可复用长度 = floor((L - 1) / chunked_prefill_size) × chunked_prefill_size
```

尾部那个不满一个 chunk 的部分**永远重算**。

默认值 `chunked_prefill_size = 8192`。代进去：**任何长度 ≤ 8192 的 prompt，可复用长度 = 0。**

不是”复用得少一点”，是**零**。一条 8000 token 的 prompt，第二次来照样从头算。而 8000 token 的 prompt 在真实业务里太常见了。

改成 2048 之后：

|  | 改之前 | 改之后 |
| --- | --- | --- |
| ≤8192 prompt 的复用率 | 0% | 75%+ |
| L=8192 冷 prefill | 3723 ms | 2169 ms |

**经验**：凡是带 `floor()` 或者整除的参数，它的行为是台阶而不是斜坡。默认值可能刚好把你钉在台阶的下沿，而你在监控上只看到”命中率低”，压根想不到是**结构性的 0**。遇到命中率异常低，先去看粒度参数，别急着怀疑负载。

---

### 四、最紧的那个池子决定谁能活下来——而它不叫 KV cache

这条最阴，因为它的失败模式是**沉默的**。

K3 有 69 层 KDA。KDA 是线性注意力，每条序列要维护一份 state：**3.0 MiB/层 × 69 = 207 MiB/序列**。这份 state 存在一个独立的池子里，槽位数由 `--max-mamba-cache-size` 控制。

我一开始的理解是：槽位不够就降级到 host 内存呗，慢点而已。

**错了。** 去读代码：

- `unified_tree_core.py`：write_through 策略下，一个没有 backing 的 device leaf 会被**直接删除**
- `mamba_component.py`：LRU 尾部的 leaf 走的就是上面那条删除路径

也就是说，mamba 槽位不够的时候，那条前缀不是”降级”，而是**连它在 host 上的 L2 备份一起消失**。你以为你有一个四倍容量的二级缓存（`--hicache-ratio 4`），实际上能进缓存的前缀条数被 mamba 槽位卡死。

`max_mamba_cache_size` 192 → 768，可缓存前缀条数直接 ×4：

|  | 192 槽 | 768 槽 |
| --- | --- | --- |
| 被驱逐前缀重访 TTFT | 2165 ms | 533 ms |

**经验**：混合架构（线性注意力 + 全注意力）的模型有**多个独立的资源池**，容量是由最紧的那个决定的，而不是由你盯着的那个 KV cache 决定的。更要命的是溢出行为不一定是优雅降级——**去读一遍驱逐路径的代码**，看它到底是 evict 还是 delete。这两个字差很多。

---

### 五、一个”服务已就绪”之后才发生的懒加载编译，能把整个四节点作业级联搞死

这是调得最久、也最气人的一个 bug。分享出来纯粹是希望别人少花这几个小时。

我在试 Mooncake Store 做 L3 存储层。现象：四个节点全部报 ready，服务正常起来了，然后**第一个请求进去，整个集群崩了**。客户端拿到 `http.client.RemoteDisconnected`，rank0 的日志里是：

```text
RuntimeError: [gloo/transport/tcp/pair.cc:553] Connection closed by peer [10.x.x.x]
    (在 _drain_async_work → work.wait() 里)
```

一个 gloo 连接错误。我第一反应是 RDMA 配置、是 gloo 超时、是 warmup 死锁——全都不是，rank0 的这个异常只是**连带伤害**。

真正的原因在另一个节点上。L3 后端要算 page hash，而这个 hash 是靠一个 JIT 编译的 C++ 扩展做的，**并且没有 python fallback**：

```text
mem_cache/utils.py  get_hash_str
  → cpp_utils/native_hash.py  _load_native_hash_module
    → torch.utils.cpp_extension.load(name="hicache_hash_cpp",
         extra_cflags=[..., "-mavx2"], extra_ldflags=["-lcrypto"])
```

三件事凑在一起，构成一个完美的陷阱：

1. 它是**懒加载**的——在**第一次 radix insert** 时才编译，也就是**服务报 ready 之后**。所以启动阶段一切正常。
2. 那几个节点上有 `libcrypto.so.3`，但**没有 `openssl/sha.h`**（缺 `libssl-dev`），而且 `ninja` 不在 PATH 上。编译失败。
3. 编译失败 → 那个节点的 scheduler 全死 → 通过 gloo 集合通信**级联**把四个节点一起拖下去。而错误报在 rank0，指向的是网络层。

顺便交代一下：这个坑我**误诊过一次**。第一次遇到的时候表现是”warmup 阶段 hang 了 600 秒”，我当时判断是 `wait_complete` 死锁，还上了 `--skip-server-warmup` 和 prefetch 超时两个”解法”。后来在另一个节点的日志第 3241 行找到一模一样的 ninja 编译错误——**从头到尾就是同一个 bug，我那两个”解法”只是绕开了触发点。**

修法两步：装 `libssl-dev`；然后在启动脚本里加 fail-fast 预检，把这个错误提前到启动阶段、报在**正确的节点**上：

```bash
if [ -n "${HICACHE_STORE:-}" ]; then
  python -c "from sglang.srt.mem_cache.cpp_utils.native_hash import \
    _load_native_hash_module as f; f()" \
    || { echo "native hash 扩展在 $(hostname) 上构建失败：装 libssl-dev" >&2; exit 1; }
fi
```

**经验**（三条，都是通用的）：

- **多节点作业里，集合通信的报错几乎永远是二手信息。** 看到 gloo/NCCL 的 “connection closed by peer”，不要在网络层找原因，去**每一个 peer 的日志里**找第一手异常。
- **“服务已就绪”不代表初始化完成。** 懒加载的编译、懒加载的 kernel、懒加载的连接，都可能在第一个真实请求时才爆。凡是有隐藏构建依赖的功能，**在启动脚本里主动触发一次并 fail fast**。这一行预检把一个几小时的排查变成一行清晰的报错。
- **一个”解法”如果说不清原理，它就不是解法。** 我用 `--skip-server-warmup` 让现象消失了，但我没解释清为什么——这个欠账后面翻倍还了回来。

---

### 六、差点发布一个完全错误的结论，因为基线是隔天的

这条关于诚实，也关于方法。

我测 L3 的吞吐代价，拿下午的 L3 数字对比上午存的基线，算出来 **“L3 掉 12–16% 吞吐”**。挺合理的：多一个 RDMA 写路径，多一轮 PP 同步，掉一成多说得过去。这个结论我差一步就写进文档了。

临发布前我想着补一个对照，就把纯生产配置重新起来、当天下午重测了一遍基线。结果：**那个下午整个集群在配置逐字节相同的情况下就是慢 10–16%。**

L3 的真实代价是**零**。全部在 ±3% 以内：

| 场景 | 开 L3 | 同日基线 |
| --- | --- | --- |
| in=1024/out=256, C=8 | 185.20 tok/s | 186.34 |
| in=1024/out=256, C=32 | 459.02 | 445.39 |
| 纯 decode, C=8 | 195.84（TPOT 39.98） | 201.36（38.93） |
| 纯 decode, C=32 | 649.57（TPOT 48.13） | 652.12（47.79） |

那个下午为什么慢，到现在**没查出来**——GPU 时钟满的 1980 MHz，没有 throttle，RDMA 计数器干净。共享集群，唯一可疑线索是一个不属于我的进程，我没权限动它。所以这一项就照原样记在文档里，标”根因未定”。

**经验**：

- **基线和被测项必须同一时段测。** 隔天的基线在共享集群上没有任何意义。这条大家都知道，但在”结论看起来很合理”的时候特别容易放过自己——**合理正是最危险的信号**，因为它让你不想再验一遍。
- 顺带一个具体的坑：**`bench_serving` 的 random-ids 用的是固定 seed。** 同一个 server 上重跑同一个 workload 会命中前缀缓存——我实测 C=8 重跑，TTFT 从 2062 ms 掉到 406 ms，”吞吐”从 186 涨到 209。**只有某个 workload 在某个 server 上的第一次运行算数。** 如果你的压测脚本重跑取平均，那个平均值是假的。

---

### 七、换后端可能不影响任何指标，但输出是错的

`--moe-runner-backend marlin` 在我这儿是**硬约束，不能改**。

H20 是 SM90，**没有 MXFP4 tensor core**。FlashInfer 的 `cutlass_sm90` MXFP4 路径在 K3 上跑出来的 logprob 是**数值错误**的——不是精度差一点，是错。Marlin 后端的做法是把 4-bit 权重反量化回 bf16 再算，慢一些，但对。

危险的地方在于：**这个错误在性能指标上完全看不见。** 吞吐、TTFT、TPOT 全部正常，服务健康，压测漂亮。如果我只用压测脚本验证，这个配置会一路进生产。

**经验**：每换一次 kernel / 量化 / attention 后端，**跑一次跨配置的 logprob 一致性比对**，别只看吞吐。低精度 kernel 在非目标架构上”能跑但算错”太常见了，而它不会给你任何信号。这个检查很便宜，漏掉它很贵。

---

### 八、选拓扑的时候，顺手看一眼 kernel 的分支条件

TP32 flat 被排除，我最初以为理由只有通信量：72.34 GB/GPU（几乎打满）、加载 838 秒、各并发点全面更差。

后来去读代码才发现，TP32 还**丢掉了两条 K3 专用的快路径**：

- 一个 fused KDA decode kernel，命中条件是 `A_log.numel() == 12`
- 一条 `_gemm_ag_up_eligible` 路径，命中条件是 `tp_size == 8`

也就是说 TP32 不只是”通信更贵”，是**代码路径更慢**。这两条在任何 benchmark 报告里都看不到，只能去 grep 源码里的 `if`。

H20（SM90）上 K3 一共有四处结构性 fast-path 缺失，都掉进 fallback：

1. **没有 MXFP4 tensor core** → Marlin 必须反量化回 bf16。（就是第七条那个）
2. **AttnRes 的 TMA kernel 是 SM100+ only** → 走通用实现。
3. **TP32 丢掉上面那两条 kernel。**
4. **HiCache 的非 staged JIT kernel 要求 `element_size % 128 == 0`** —— K3 的 MLA head_dim 是 **576 = 512 latent + 64 rope**，差 64 字节不整除，于是掉到 staged 变体。差 64 字节。

**经验**：新模型 + 非最新架构的组合，快路径的命中条件常常写成硬编码的数字比较（`tp_size == 8`、`numel() == 12`、`% 128 == 0`）。**在定拓扑之前，去 grep 一遍这些 `if`。** 一个看起来无关的并行度设置，可能顺手把你踢出一条 fused kernel。

---

### 九、顺便说说 K3 的架构——它的几个设计取舍很值得单独看

上面那些坑，根子都在架构上。这部分单独讲讲，因为 K3 有两个设计我觉得挺漂亮。

### 骨架：69 层 KDA + 24 层 MLA，而且 MLA 不加位置编码

```text
architectures = ["KimiLinearForCausalLM"]，model_type = kimi_linear
93 层，其中 full_attn_layers = [4, 8, ..., 92, 93]（共 24 层走 MLA）
                              其余 69 层走 KDA（线性注意力）
hidden = 7168，intermediate = 33792，96 个注意力头
max_position_embeddings = 1048576（1M），vocab = 163840
first_k_dense_replace = 1（第 1 层是 dense FFN，之后才 MoE）
```

MLA 侧：`kv_lora_rank=512`，`q_lora_rank=1536`，`qk_nope_head_dim=128`，`qk_rope_head_dim=64`，`v_head_dim=128`。

有一条值得单独拎出来：**`mla_use_nope = true`** —— K3 那 24 层全注意力**不加 RoPE**（代码里 `skip_rope=True`），位置信息完全交给 69 层 KDA 承担。head_dim 拼起来 576 = 512 + 64，就是第八条里差 64 字节那个。

### 设计一：LatentMoE —— 2.8T 而不是 5.4T

```text
896 个 routed 专家，top-16，2 个共享专家
routed_expert_hidden_size = 3584     ← 关键
moe_intermediate_size = 3072
路由：sigmoid + noaux_tc + renormalize
```

routed 专家**不在 7168 维 hidden 空间里工作**，而是先降到 **3584 维 latent 空间**。于是单个专家 **33.0M** 参数，而不是 66.1M。

**这就是总参数 2.8T 而不是 5.4T 的直接来源。**（同时也是 MoonEP 接不上的原因——专家权重的形状和所在空间都不是常规 FFN。）

### 设计二：SiTU-GLU —— 为 4-bit 量化提前铺的路

这个我最喜欢。激活函数 `hidden_act = "situ"`，两个系数 `beta = 4.0`、`linear_beta = 25.0`，展开是：

```text
gate = 4 · tanh(gate/4) · sigmoid(gate)
up   = 25 · tanh(up/25)
```

**两条分支都被 tanh 硬性有界。**

这就掐死了激活值的 outlier——而 outlier 恰恰是 4-bit 量化最难处理的东西。**所以 K3 能做原生 MXFP4 QAT：量化不是训练完之后加上去的，是模型设计的时候就为它铺好了路。** 这种”为部署反向约束模型结构”的做法，我觉得会越来越多。

量化布局本身：`mxfp4-pack-quantized`，group_size 32，num_bits 4，scale 用 uint8（E8M0），对称量化。范围就是第一条讲的那个——只有 routed 专家。

---

### 最后：生产配置长什么样

绕了这么一大圈，落地就是这些：

```text
--tp-size 8 --pp-size 4              # TP 在机内走 NVLink，PP 跨机只传 activation
--moe-runner-backend marlin          # 强制：SM90 上 flashinfer MXFP4 算错
--decode-attention-backend flashmla
--kv-cache-dtype fp8_e4m3            # 杠杆在 attention，这条直接换 batch 容量
--chunked-prefill-size 2048          # 复用率 0% → 75%+，别用默认 8192
--enable-hierarchical-cache --hicache-ratio 4
--max-mamba-cache-size 768           # 最紧的池子，决定能缓存多少条前缀
--context-length 65536 --mem-fraction-static 0.85
--max-running-requests 32
--enable-cache-report                # 生产常开，没它就是盲飞
```

端到端收益（in=1024 / out=256）：

| 并发 | 优化前 | 优化后 | TTFT |
| --- | --- | --- | --- |
| C=8 | 162.7 tok/s | 207.1 | 3596 → 2044 ms |
| C=32 | 444.4 tok/s | 547.7 | 6461 → 5350 ms |

另外两件事，写在这儿供参考：

- **Mooncake Store 做 L3 是通的，而且零吞吐代价**（第六条那张表）。我验证过它确实在起作用：日志里 `completed=8128 matched=6144 loaded=1984`——6144 来自 host 层，**1984 是从存储拉回来的**。但 768 个 mamba 槽已经能装 768 条 8k 前缀，**目前没有超出这个容量的需求**；而开它要付一个 master 单点 + 每节点 160 GB pinned 内存 + 第五条那个隐藏依赖。所以**留作按需开启，不进默认**。
- **投机解码（DSpark）排除了。** 硬约束是它要求 `pp_size == 1`，跟 PP4 直接冲突。就算改成 pp1：drafter 每步加约 61 ms，**盈亏平衡点要 accept_len ≥ 3.23**，而真实中文长文实测只有 **1.2–1.9**。换算下来 pp1+DSpark 是 16.9 tok/s，TP8×PP4 是 40.3 tok/s。**投机解码不是免费加速，它有一个明确的盈亏平衡点，先量你自己数据上的 accept_len 再决定。**

---

### 总结

1. **动手前先拆 decode 的字节预算。** 杠杆在 attention（68 GB）不在 MoE（24 GB），这个账在 config 上就能算。
2. **找一个”该开销为零”的参照系。** 它给你理论上限，一次实验就能排除一整类方案。
3. **带 `floor()` 的参数是台阶不是斜坡。** 默认 chunked_prefill=8192 让所有 ≤8192 的 prompt 复用率**恰好为 0**。
4. **容量由最紧的池子决定，而它不一定是 KV cache。** 而且要去读驱逐路径——evict 和 delete 差很多。
5. **“服务已就绪”不等于初始化完成。** 懒加载的编译会在第一个请求时爆，而集合通信的报错永远是二手信息。
6. **基线必须同日。** 结论”看起来很合理”是最危险的信号。顺带：固定 seed 的压测只有首跑算数。
7. **换后端要比 logprob，不只看吞吐。** 低精度 kernel 在非目标架构上会”能跑但算错”，指标上完全无声。
8. **定拓扑前先 grep kernel 的 `if`。** `tp_size == 8`、`numel() == 12`、`% 128 == 0` 这类硬编码条件决定你走不走快路径。
9. **架构决定优化空间。** LatentMoE 的 3584 latent 换来 2.8T 而非 5.4T；SiTU 的双边有界换来原生 MXFP4 QAT。读懂这两条，前面八条都是推论。
