---
title: "Adding Temperature Sampling to Diffusion Language Models in SGLang: Why It's Not a One-Line argmax Replacement"
date: 2026-09-25T22:23:55+08:00
slug: "sglang-dllm-temperature-sampling-pitfalls"
summary: "Uncovering three unwritten invariants underneath greedy argmax when adding per-request temperature / top-p / top-k sampling to SGLang's dLLM path—boosting LLaDA2.1-mini GSM8K majority-vote accuracy from 0.870 to 0.943 while keeping 85%–94% of greedy throughput."
tags: ["SGLang", "Diffusion LLM", "Sampling", "Inference"]
categories: ["LLM Inference & Transport"]
math: false
ShowToc: true
TocOpen: false
---

> **Language Note**: This technical post is currently written in **Chinese** (originally published on [Zhihu Column](https://zhuanlan.zhihu.com/p/2086943355309647404)). An English summary is provided below, followed by the full Chinese engineering write-up, benchmarks, and code snippets.
>
> **Executive Summary**: Uncovering three unwritten invariants underneath greedy argmax when adding per-request temperature / top-p / top-k sampling to SGLang's dLLM path—boosting LLaDA2.1-mini GSM8K majority-vote accuracy from 0.870 to 0.943 while keeping 85%–94% of greedy throughput.

---

> 给 SGLang 的 dLLM 推理路径加 per-request temperature / top-p / top-k。本来以为是把一行 `argmax` 换成 `multinomial`，结果发现这一行底下压着三个没人写下来的约定。记录一下踩的坑，特别是那几个“看似自然的做法恰好是错的”的地方。

---

改完之后，LLaDA2.1-mini 在 gsm8k 上用 16 次采样做多数投票，准确率从 greedy 的 **0.870 提到 0.943**；采样请求的吞吐保持在 greedy 的 **85%-94%**，greedy 请求本身一点不受影响。

下面记录踩的坑，重点是那几个「最自然的做法恰好是错的」的地方，最后讲讲这件事对后续有什么用。

### 模型是怎么吐字的

拿 LLaDA2.1-mini 当例子，这是个扩散语言模型（diffusion LLM，下面叫 dLLM）：

```text
结构         MoE，20 层，hidden 2048，256 个专家 / 每 token 激活 8 个
词表         157184
mask token   id 156895，写出来是 <|mask|>
block_size   32
```

和 GPT 那种自回归（AR）模型最不一样的地方是：**AR 一次 forward 吐一个 token，dLLM 一次 forward 吐一整块。**

具体来说，给它一个 prompt，后面接 32 个 mask：

```text
Question: Why is the sea salty? Answer: [M][M][M][M][M] ... [M]     <- 32 个
```

一次 forward 出来的是 `[32, 157184]` 的 logits —— 32 个位置，每个位置都对全词表给了一个分布。但它不会把 32 个位置一次全填掉，只填那些「有把握」的：

- 位置 1 大概率是 `The`（紧跟在 `Answer:` 后面），softmax 概率 0.95，超过阈值 0.5，**敲定**
- 位置 2 `sea`，0.88，**敲定**
- 位置 18？这会儿句子还没成形，最高的那个词可能才 0.12，**不敲定，下轮再说**

没敲定的位置继续是 mask，带着新填好的上下文再跑一次 forward。这么来回几轮，块就满了。

实测 greedy 下平均每次 forward 敲定 2.2 个位置，填满 32 个要 **14.63 次 forward**。这就是 dLLM 相对 AR 的加速来源 —— AR 填 32 个位置老老实实要 32 次。

记住这个结构，下面所有的坑都长在它上面：

```text
一次 forward -> 每个位置一个分布 -> 算一个 confidence -> 过门限的敲定，其余留到下轮
```

### 让 temperature=0.8 真的有用

发现的问题很朴素：dLLM 这条路径上，用户传的 `temperature` / `top_p` / `top_k` **被完整地接收、传递、然后丢掉**。

```text
$ grep -rniE "sampling|temperature|top_p|top_k|greedy" python/sglang/srt/dllm/
0 hits，7 个文件一个都没有
```

`POST /generate` 带 `temperature=0.8, top_p=0.95`，返回的东西和 `temperature=0` 逐字节相同。不报错，不警告，就是没用。

这不只是「少个功能」。一个只会 greedy 的引擎，同一个 prompt 问 n 遍拿到的是 n 份一模一样的答案，所以所有「从多个不同答案里挑」的用法 —— 多数投票、best-of-n、强化学习的 rollout、合成数据 —— 在 dLLM 上全都没法做。

看到这儿第一反应都一样：那三处 `argmax` 换成 `multinomial` 不就完了？

```python
- x = logits.argmax(dim=-1)
+ x = torch.multinomial(softmax(logits / T), 1)
```

但是上面那个流程里，`argmax` 其实出现了两次，而这两次是完全不同的东西：

```python
x        = logits.argmax(dim=-1)       # 写什么词    <- 这个该换成采样
p        = probs.max(dim=-1).values    # 有多大把握  <- 这个换成什么？
transfer = p > threshold               # 敢不敢敲定
```

第二行才是真问题。**采样改的是「写什么」，但「有多大把握」这个量也必须跟着变 —— 而它该变成什么，完全不显然。**

这两行在原代码里紧挨着，读起来像同一件事的两个分量，其实是两件事。

### 意外发现 1：最自然的那个答案，把吞吐打到 37%

用被采样的那个 token 自己的概率当 confidence。这是最自然的答案，而且**参考实现就是这么干的** —— LLaDA2 官方 `modeling_llada2_moe.py` 里的 `_sample_with_temperature_topk_topp` 返回 `(x0, x0_p)`，`x0_p` 就是被采样 token 过滤重归一化之后的概率。

照着抄，跑起来。gsm8k 0.790，还行。然后看吞吐：

```text
greedy    213.73 tok/s
sampled    78.87 tok/s      <- 37%
```

比自回归还慢。挂 profiler 之前先看了一眼 forwards/block：

```text
greedy     14.63
sampled    44.10            <- ？？？
```

块是 32 个位置，用了 44 次 forward —— 这意味着**每次 forward 平均敲定不到一个位置**，dLLM 的并行性被完全打掉了。

想明白之后有点想笑。**被采样的 token，按定义就不是 argmax 那个**，它的概率系统性地低于 argmax 的概率。而阈值 0.5 是给 argmax 概率定的，greedy 下一个位置随随便便就能过；但一个采样出来的 token 想让自己的绝对概率超过 0.5，那得是分布已经尖到几乎只剩一个选项 —— 可那种情况下采样本来也采不出别的东西。

结果就是**几乎所有被采样的位置都过不了门**。算法里有个「一轮下来一个都没过就强制敲定最高的那个」的兜底分支，于是每次 forward 就走这个兜底分支敲定 1 个位置。44.10 就是这么来的。

这个坑真正恶心的地方在于：**它不报错，准确率也还看得过去（0.790）**。如果只跑 accuracy 不看吞吐，这一版能一路合进去。

### 换成「相对概率」？也不行，但错法不一样

既然绝对概率的问题是「和 argmax 不在一个量级」，那就衡量相对的：抽中的这个 token，相对这个位置最可能的那个词，差多远？

```text
r = exp((z_t - z_max) / T)        z 是 raw logit；T=1 时这就等于 p_token / p_argmax
```

抽中 argmax 时 `r = 1`，抽中冷门词时 `r` 小。看起来很对。跑：

```text
gsm8k            0.505      <- 直接对半砍
forwards/block   11.60      <- 比 greedy 还快
```

「比 greedy 还快，而且答案一塌糊涂」这个组合本身就说明问题了：**它在乱敲定。**

因为 `r` 只回答了「抽中的这个词离最优有多远」，**完全没回答「这个位置定下来了没有」**。一个 flat 到爆的分布（模型根本不知道该写啥），你从里面抽一个词出来，它相对 argmax 可能只差一点点，`r` 很大，于是 —— 敲定。把一个模型根本没想好的位置，用一个随机词焊死了。

两次失败合起来，答案就摆在那了：**这俩问题是正交的，那就都问。**

```text
confidence = min(p_argmax, r)        其中 r = exp((z_t - z_max) / T)

  p_argmax   这个位置定下来了吗      <- greedy 自己那道门，一个字没改
  r          抽中的词放这儿靠谱吗    <- 采样带来的新问题
```

四个方案实测（LLaDA2.1-mini，gsm8k 200 题，temperature=0.7）：

```text
confidence 定义                       gsm8k         forwards/block
------------------------------------------------------------------
argmax 概率（只在提交点采样）         0.26-0.28     -
采样 token 绝对概率（= 参考实现）     0.790         44.10
只有相对项 r                          0.505         11.60
min(p_argmax, r)   <- 最终方案        0.800-0.815   16.81
------------------------------------------------------------------
greedy                                -             14.63
```

先提醒一句：0.790 和 0.800-0.815 之间那点差距没有意义（第九节会讲为什么 gsm8k 在 dLLM 上会自己飘好几个点）。这张表里真正说明问题的是 0.505、0.26 和 44.10 这三个数 —— 它们远远超出了噪声。

这个式子有两个性质，舒服得不太像是凑出来的：

**一、抽中 argmax 时 `r = 1`，`min` 退化成 `p_argmax`，和 greedy 逐字节一致。** 所以这不是另起炉灶的一套规则，而是 greedy 的严格推广。这条有专门的单测钉住。

**二、temperature 调高，`r` 自动变大。** `exp((z_t - z_max) / T)`，T=1 时是 0.26，T=2 时开方变成 0.51，刚好过门。也就是说「我要更随机」这个请求，会自动翻译成「我更愿意敲定冷门选择」。**这个方向性是公式自带的，不需要额外写规则。**

### 一个具体位置上到底发生了什么

真机跑出来的两条输出，分叉点就在 `because` 后面：

```text
greedy    The sea is salty because of the accumulation of minerals and salts from rivers...
sampled   The sea is salty because minerals from land wash into the ocean through rivers...
```

假设这个位置的分布是（**下面几个概率值是示意，用来说明机制，不是实测分布**）：

```text
of         0.42     <- argmax
 minerals   0.11
 it         0.08
 ...
```

四种 confidence 定义在这一个位置上的表现：

```text
greedy          写 of，        confidence = 0.42            -> 0.42 < 0.5，不敲定，留到下轮
绝对概率版      写 minerals，  confidence = 0.11            -> 永远过不了 0.5，走兜底
只有相对项      写 minerals，  r = 0.11/0.42 = 0.26         -> 不敲定（这次碰巧对）
min 版          写 minerals，  min(0.42, 0.26) = 0.26       -> 不敲定，留到下轮
```

「留到下轮」才是质量的来源 —— 模型还没想好的地方，抽出来的冷门词先别急着焊死，等上下文长出来再看。

### 意外发现 2：采样破坏了一个从来没人写下来的终止条件

块填满了之后还没完。`JointThreshold` 这个算法有个 post-edit 阶段（token-to-token，简称 T2T）：回头看已经填好的块，把写得不好的位置改掉。

改的条件是这个：

```python
t2t = (p > edit_threshold) & (input_ids != x)
```

而 `edit_threshold` 的默认值是 **0**。所以这个谓词实际上就是一句话：**模型现在的最优选择 != 现在写着的词。**

greedy 下这玩意儿收敛得飞快，实测 **83.2% 的块只花 1 轮 post-edit**。为什么？因为 `argmax` 是确定的 —— 改一次之后模型和自己达成一致，`input_ids == x`，谓词变假，停。

**这里藏着一个不动点，而它的存在完全依赖于「x 是确定的」这件事。**

采样一进来，不动点没了。每轮都重新抽，minerals 抽成 salts 抽成 sediment 抽成……`input_ids != x` **恒真**。块永远不收敛，只能靠 `max_post_edit_steps=16` 这个预算硬停。

实测：**92.4% 的采样块把 16 轮预算全烧光。** 烧完了输出还不一定更好，纯粹是 forward 打水漂。

修法还是那个 `r`：**只有当现在坐在这个位置上的那个词，本身都算不上一个合理抽样时（`r(当前 token) < threshold`），才准改它。**

注意这里只用了相对那一半，没用 `p_argmax`。因为 `p_argmax` 问的是「要不要给这个位置做决定」，而 post-edit 阶段这个决定早就做过了。

```text
post-edit forwards/block    16.01  ->  1.21
预算吃满率                  92.4%  ->  0%
```

### 意外发现 3：最自然的修法，会把采样悄悄抹掉

上面那个不动点，我第一次想到的修法不是这个，而是一个看起来更通用的：

**只允许往「分数更高」的 token 编辑。**

单调，一定收敛，不用引入新概念，听起来像个教科书级别的收敛保护。

写完跑单测，`mixed batch: sampled row differs` 挂了。

盯了一会儿才反应过来 —— **单调爬山法，爬到顶就是 argmax。** 你每次只让它往更高分的方向改，改够了次数，整个块就回到 greedy 的输出了。采样等于白开。

这个坑比前面几个都阴险：

- 它不报错
- 它不慢，收敛得还挺快
- 它输出的东西看起来完全正常 —— 因为就是 greedy 的输出
- accuracy 也不掉 —— 当然不掉，它就是 greedy

唯一的症状是 `temperature` 又一次变成了装饰品。也就是说，我们一开始要修的那个 bug，绕了一圈，用一种更隐蔽的方式回来了。

现在有个单测专门盯这条：`test_sampled_tokens_are_not_reverted_to_argmax`，注释里写明了「这个 guard 不能是爬山法」。

### 意外发现 4：正确性的设计，顺手决定了能用哪个 kernel

这条是纯意外收获。

先说为什么 dLLM 的采样开销和 AR 不是一个量级。词表 157184，**一个请求一次 forward** 的 logits 就是 `[32, 157184]` = 500 万个数，bf16 下 10MB。并发 32 就是 **322MB，每次 forward**。

而 PyTorch 那条标准采样路径要算 top-p，得对全词表排序。也就是：

```text
157184  x  32 个位置  x  32 个请求  =  每次 forward 排 1.6 亿个元素
```

AR 模型每请求每步只排 1 次，**dLLM 是 block_size = 32 倍**。在 AR 里无关紧要的开销，到这儿直接成了主要瓶颈 —— 这也解释了为什么一开并发就塌。

flashinfer 有个拒绝采样的实现 `top_k_top_p_sampling_from_probs`，不排序。但它有个前提：**它返回的只有 token id**。如果你的 confidence 需要「过滤重归一化后的概率分布」（参考实现正是如此），你就拿不到，只能自己排序。

而我们的 `r = exp((z_t - z_max) / T)` —— **只需要 raw logits 和 temperature**。过不过滤、怎么归一化，跟它一点关系都没有。

于是直接换上：

```text
conc=8     +44%
conc=32    +38%
```

**一个为了正确性做出的设计选择，顺手把性能路径也解锁了。** 反过来说：如果当初照抄参考实现，用归一化后的概率当 confidence，就被绑死在排序路径上了 —— 而且大概率意识不到是 confidence 的定义把自己锁在了那儿。

### 意外发现 5：测试根本没有 oracle

写测试的时候想当然：跑一遍 greedy 记下输出，改完代码再跑一遍，逐字节比对相同就行。

跑出来 **15⁄16**。

第一反应是我改出 bug 了。查了半天，最后做了个对照实验：**把同一份代码（完全相同的 build）重启一遍进程，再跑一次。** 结果还是 15/16。

继续测，发现更麻烦的：

```text
同进程，同 batch size，重复请求        16/16
同进程，conc=1  vs  conc=8              1/32
同一份代码，重启进程                   15/16
```

**batch size 本身就会改输出。** 这件事本身很好理解（kernel 选择、归约顺序都跟 shape 走），但它直接毁掉了一个我本来最想要的测试：

「混合 batch 里，greedy 请求不受采样邻居影响」—— 这是最容易出 gather/scatter 索引 bug 的地方，**也是唯一能抓住第六节那个爬山法坑的测试**。

可是在 GPU 上，「greedy 请求单独跑」和「greedy 请求和采样请求一起跑」，**batch size 就不一样**，输出本来就会不同。逐字节比对在这里根本不成立。

最后的处理：**这条测试整个搬到 CPU 单元测试里去**，用合成 logits 喂进算法，每步回放同一份固定 logits。这样模型只有一个固定「意见」，任何多出来的一步都能归因到算法，而不是归因到漂移。GPU 那边只留一条最粗的端到端回归 —— 确认参数真的走到了 `step()` 里面，这是原本那个 bug 的直接守卫。

教训：**在写断言之前，先花十分钟量一下你的「基准」本身有多不稳。** 我差点把两天时间花在追一个不存在的 bug 上。

### 意外发现 6：用 pass@1 衡量采样，从一开始就量错了

功能做完，我拿官方的 `few_shot_gsm8k.py` 跑了一遍，得到这么一组数：

```text
greedy               0.825
temperature=0.7      0.800
```

看起来像是「采样掉了 2.5 个点」，我一度也是这么写进 PR 的。后来回头想，这个比较有两个问题。

**问题一：这两个数根本不能比。** 第八节说 batch size 会改输出，那它会不会也改准确率？同一个 server，同样是 greedy，只改评测脚本的并发数：

```text
--parallel 8       0.840
--parallel 32      0.860
--parallel 128     0.875
```

光改并发就差了 3.5 个点，比上面那 2.5 个点的「差距」还大。把并发固定在 32 重新比：greedy 0.860，temperature=0.7 0.855，基本没差。**在 dLLM 上，两次 gsm8k 跑分差几个点，不固定并发的话，什么也说明不了。**

**问题二：更根本的 —— pass@1 本来就不是衡量采样的指标。** 单次采样的准确率低于 greedy，这是 T>0 的正常现象，不是 bug。没有人是为了「单次答得更好」才开 temperature 的。采样的意义在于**能拿到多个不同的答案**，而 `few_shot_gsm8k.py` 每道题只采一次，结构上就测不出这个。

所以我另写了个脚本，每道题采 16 次，做多数投票（maj@k，就是 k 个答案里出现最多的那个）。greedy 在同一个脚本、同一个 server 上跑，保证可比：

```text
LLaDA2.1-mini，gsm8k 200 题，temperature=0.7，top_p=0.95

greedy                        0.870
采样 pass@1（16 次的平均）    0.837
采样 maj@4                    0.910
采样 maj@8                    0.929
采样 maj@16                   0.943
采样 pass@16（任意一次对）    0.965
```

按题配对看：16 次投票修对了 15 道 greedy 做错的题，只弄错了 1 道 greedy 做对的题。McNemar 检验 p = 5e-4，不是运气。

看两道具体的题，更能说明 greedy 的问题在哪：

```text
题目：Sandra 每次帮邻居带孩子能拿到 9 个鸡蛋。一个西班牙布丁要 3 个鸡蛋，
      她要做 15 个布丁，需要带几次孩子？
正确答案 5
greedy       55
16 次采样    5 出现 15 次，55 出现 1 次
题目：John 有 10 公顷菠萝地，每公顷 100 个菠萝，每 3 个月收一次，一年收多少个？
正确答案 4000
greedy       40000
16 次采样    4000 出现 9 次，40000 出现 7 次
```

第一道题，greedy 走的那条路恰好是 16 条路里最偏的一条。greedy 只有一条路，走偏了就没有第二次机会；采样走 16 条路，偏的那条会被投票淘汰。第二道题就险得多，9 比 7，说明模型在这道题上是真犹豫。

这组数也反过来说明了**第四节那个两道门的设计是对的**：如果采样出来的 16 条路大多是乱敲定的垃圾（比如「只有相对项」那个 0.505 的方案），投票是投不回来的。多数投票能从 0.870 涨到 0.943，前提是每条采样路径本身质量过关。

### 意外发现 7：怎么证明「抽得对」

gsm8k 涨分只能说明「整体有用」，不能说明「分布是对的」。比如有个下标写错，把 A 请求的 temperature 用到了 B 请求身上，准确率可能照样好看。

所以要直接验证：固定一组 logits，让采样器抽几万次，数每个词被抽中的次数，和理论分布（softmax(z/T) 再按 top-k / top-p / min-p 过滤）做卡方检验。一个 batch 里同时塞 4-5 个参数各不相同的请求，下标一错，拟合立刻挂。

第一次跑，一堆「泄漏」：采样器抽中了理论上被 top-k 过滤掉的词。flashinfer 和 torch 两个后端都有。

以为抓到了大 bug。结果换了一个**完全精确**的参考采样器（先重归一化再 multinomial），泄漏率一模一样。问题不在采样器，在我的「理论分布」。

**原因是 bf16。** 模型输出的 logits 是 bf16，精度只有 8 位尾数。157184 个 logits 转成 bf16 之后，只剩大约 2884 个不同的值 —— 大量的词分数一模一样。于是在 top-k 的边界上，有 3 到 15 个词**并列第 k 名**：

```text
「前 40 个词」到底是哪 40 个？
第 38、39、40、41、42 名分数完全相同 —— 没有唯一答案
```

我的参考实现排序时选了其中几个，采样器选了另外几个，双方都没错，是「前 k 个」这个问题本身在 bf16 下没有唯一答案。改用 fp32 logits 之后，泄漏归零。

**第二个坑更隐蔽：GPU 上 float32 的 cumsum 不是单调的。** 我做卡方分桶时用累加和算每个词落在哪个桶，默认累加和是递增的，最后一个元素最大。可是 GPU 的 cumsum 是并行扫描，浮点误差让中间某个值可以比最后一个还大，于是算出来的桶号越界，触发 device-side assert，进程直接死掉。

最气人的是它死得很安静：两个种子的实验跑到第 8 行和第 4 行就没输出了，我一开始以为是 shell 超时。换成 CPU 上 float64 算、并用实际最大值定桶数之后才正常。

最终结果：

```text
两个种子共 132 次卡方检验
p < 0.05 的有 7 次      （采样器完全正确时期望 6.6 次）
p < 0.01 的有 2 次      （期望 1.3 次），换个种子重跑都通过了
没有一次抽到被过滤掉的词
```

失败次数和纯随机期望的一样多，这就是「分布是对的」在统计上的样子。另外 `min_p` 这个分支，这是它第一次真正在 GPU 上跑，两个后端都过了。

### 两个零碎但值钱的坑

**`.float()` 那一下。** confidence 函数里有这么个东西：

```python
logits = logits.float()             # 322MB bf16 -> 644MB fp32，每步两次
top    = logits.max(dim=-1).values
```

问题是**根本不需要整块转**。需要 float 精度的是归约完的那两个 `[N]` 向量，不是 `[N, 157184]` 那个大家伙：

```python
top = logits.max(dim=-1).values.float()      # 归约完再转
```

删掉之后 conc=32 涨 6%。

**flashinfer 的 JIT。** 第一次调用要现场编译。没预热就跑 benchmark：

```text
conc=1 冷启动     71.76 tok/s
conc=1 预热后    190.23 tok/s
```

差 2.6 倍。足够让人得出「flashinfer 反而更慢，还是用 torch 吧」这种完全相反的结论。

### 最后的数字

准确率，LLaDA2.1-mini，gsm8k 200 题，temperature=0.7，top_p=0.95，同一脚本、同一 server：

```text
greedy             0.870
采样 maj@8         0.929     +5.9
采样 maj@16        0.943     +7.3
```

吞吐，H20 / SM90 tp1，ShareGPT，max_new_tokens=256，temperature=1.0 + top_p=0.95 对比同一 build 的 greedy：

```text
并发     采样 tok/s     greedy tok/s     比值
---------------------------------------------
  1        190.23          219.40        87%
  8        597.02          638.51        94%
 32        792.73          935.23        85%
```

起点是照抄参考实现时 conc=1 的 37%。

剩下这 6%-15% 的差距不是额外开销，是设计本身的代价：没把握的位置要推迟到下一轮再敲定，forwards/block 从 greedy 的 14.63 变成 16.81，按这个比例算应该是 87.0%，实测 86.7%，对得上。

greedy 请求没有任何退化 —— 全是 greedy 的 batch 根本不进新代码，吞吐和改动前的差异在运行噪声以内。

### 这件事起了什么作用，后面能用来干什么

**直接作用有三个。**

第一，**修了一个静默 bug。** 以前传 `temperature=0.8` 等于没传，现在参数真正生效。暂时还不支持的参数（重复惩罚、`logit_bias`、语法约束等）会打一次警告，`sampling_seed` 会直接报错 —— 至少不再假装支持。

第二，**让 dLLM 能给出不同的答案。** 这是后面所有用法的前提。

第三，**定下了「采样 token 靠什么敲定」这个规则。** `min(p_argmax, r)` 这两道门，以及 T2T 的不动点，是后面任何 dLLM 解码算法接入采样时都绕不开的问题。现在有一套实测过的答案和单测守着，后来的人不用再踩一遍前面那几个坑。

**对后续能带来什么：**

- **强化学习训练。** 这可能是最重要的一个。GRPO 这一类 on-policy RL 算法，要对同一个 prompt 采一组不同的回答，再按奖励比较优劣。只会 greedy 的引擎给的一组回答全是一样的，优势全是 0，什么也学不到。SGLang 本身就常被 RL 框架拿来当 rollout 引擎，dLLM 要走这条训练路线，采样是第一块砖。
- **测试时扩展（test-time scaling）。** 多数投票已经实测了 +7.3 个点。更进一步的 best-of-n 配合奖励模型打分、验证器筛选，都建立在「候选答案之间有差异」上。
- **合成数据和蒸馏。** 同一个问题拿到多种解法，是做数据增强的基本需求。
- **补齐剩下的采样参数。** 采样逻辑现在集中在一个地方（`DllmSamplingPlan`），重复惩罚、`logit_bias`、语法约束、确定性采样这些，后面都有明确的接入点。
- **评测方法本身。** 「dLLM 的 gsm8k 会随并发飘 3.5 个点」这个发现，对之后所有 dLLM 相关 PR 的精度对比都适用：不固定并发，几个点的差距说明不了问题。

### 总结

这活儿最后的代码量是 +545 行，其中核心逻辑大概 120 行。而 diff 里被删掉的那个 `argmax`，确实就是三行。

真正花时间的几件事，事后看有一个共同点：

- **confidence 该是谁的概率** —— 原代码里 `x` 和 `p` 写在相邻两行，读起来像同一件事，其实是两件事
- **T2T 的不动点** —— 从来没人写下来过，它只是「argmax 是确定的」这个事实的副产品
- **测试的 oracle** —— 「同样的输入给同样的输出」这个假设，在 batched GPU 推理上不成立
- **评测的指标** —— 「pass@1 能衡量解码改动」这个假设，对采样不成立，对 dLLM 连并发都得固定

**它们都不是 bug，是隐式约定。** 代码能跑，注释也没骗人，只是有些前提从来没被写下来过 —— 因为在一个只有 greedy 的世界里，它们永远成立，没有写下来的必要。

而「给它加个 temperature」这件事，恰好把这些前提一次性全破坏了。

（相关：SGLang dLLM Serving roadmap，sgl-project/sglang#39499 Phase 3）

---
