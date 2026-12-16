---
title: "Projects & Selected PRs"
description: "Main open-source projects (SGLang-Omni · SGLang · Mooncake · Relax · AReno) and representative pull requests"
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

A curated archive of my architecture designs and merged pull requests across my five main open-source projects (**SGLang-Omni**, **SGLang**, **Mooncake**, **Relax**, and **AReno**) as well as broader AI compiler & RL ecosystems.

---

## 1. SGLang-Omni (Maintainer)

**Repository**: [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni) — High-performance serving runtime for real-time multimodal (ASR / TTS / Omni) intelligence.

- **Ming-Omni-TTS CUDA Graph & Stream Isolation** ([PR #3496](https://github.com/sgl-project/sglang-omni/pull/3496), merged): Enabled breakable prefill CUDA Graphs, moved the stop head out of the tail graph to overlap acoustic steps, and isolated the AudioVAE stream (**+19.6%** throughput on H200).
- **MiniCPM-o Code2Wav Precomputation & Compile Warmup** ([PR #2871](https://github.com/sgl-project/sglang-omni/pull/2871), merged): Precomputed Euler-grid adaLN modulations (−430 kernel launches/call) and warmed up `torch.compile` at serving shapes (**−9%–10%** latency).
- **Voxt Native C++/MLX Python-Free Streaming Speech Runtime**: Ported 4 production speech models to native C++/MLX:
  - `MOSS-Transcribe-Diarize` ([PR #2644](https://github.com/sgl-project/sglang-omni/pull/2644), merged, **39% faster**)
  - `Nemotron 0.6B RNNT` ([PR #2676](https://github.com/sgl-project/sglang-omni/pull/2676), merged, **64× RTF**, **2.1× faster**)
  - `SenseVoice Small + Silero VAD` ([PR #2688](https://github.com/sgl-project/sglang-omni/pull/2688), merged, **159× RTF**, **4.1× faster**, memory cut from 12.17 GB to **2.58 GB**)
  - `Parakeet TDT 0.6B v3` ([PR #2689](https://github.com/sgl-project/sglang-omni/pull/2689), merged, **139× RTF**, **2.5× faster**)
- **Whisper ASR / AuK TTS / LLaDA2-Uni MoE Tensor Parallelism**:
  - Bucketed encoder CUDA Graphs, atomic prefill with request merging, QKV fusion, and FlashInfer LayerNorm for Whisper ASR (**+71%** concurrent throughput, merged); shared `SGLangGenerationEngineBuilder` across 4 ASR pipelines;
  - Fused DiT blocks with bucketed CUDA Graph Euler-step replay for AuK TTS (merged);
  - Tensor Parallelism for LLaDA2-Uni MoE (TP=2 halving VRAM to 15.2 GB; see [engineering post](/en/posts/sglang-omni-llada2-uni-tensor-parallelism/)); `sgl-omni check-gpu` diagnostic CLI.

---

## 2. SGLang (Contributor)

**Repository**: [sgl-project/sglang](https://github.com/sgl-project/sglang) — Fast serving framework for Large Language Models and Vision-Language Models.

- **Mooncake TENT Backend for PD Disaggregation** ([PR #47025](https://github.com/sgl-project/sglang/pull/47025) & [PR #52946](https://github.com/sgl-project/sglang/pull/52946), merged): Abstracted `KVTransferEngine` with foreground/background `TransferIntent` tagging, multi-NIC backlog/bandwidth splitting, QP-pool isolation, and default `closest_tier_only` topology routing—cutting KV transfer latency by **40%–45%** under NIC congestion (see [deep-dive post](/en/posts/sglang-mooncake-tent-rdma-incast-gpu-topology/)).
- **Diffusion LLM (dLLM) Sampling**: Implemented per-request `temperature / top-p / top-k` sampling in SGLang's dLLM path, lifting LLaDA2.1-mini 16-sample majority-vote GSM8K accuracy from **0.870 to 0.943** while retaining **85%–94%** of greedy throughput (see [blog post](/en/posts/sglang-dllm-temperature-sampling-pitfalls/)).
- **Diffusion VAE Kernel Fusion & Cache Correctness**: Extended Wan VAE fast paths to Qwen-Image VAE (fused RMSNorm+SiLU, eliminated NCHW fallbacks), authored a Triton NHWC nearest-upsample kernel (**~7.5×** faster than aten NHWC) hitting all 29 fusion sites, and fixed MiniMax-H3 AdaLN transactional cache rebuild crashes (all merged).

---

## 3. Mooncake (Maintainer — TE / TENT)

**Repository**: [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) — KVCache-centric disaggregated architecture and high-speed transfer engine behind Kimi.

- **`closest_tier_only` Topology-Aware RDMA NIC Selection in TENT** ([PR #5726](https://github.com/kvcache-ai/Mooncake/pull/5726), merged): Restricted both sender and receiver NICs to the closest PIX topology tier, eliminating cross-root-complex DMA slow drain and PFC back-pressure; on `8×H20 + 4×400G CX7` under 3:1 incast, **reduced PFC pause frames from 161,667 to 0** and P99 tail latency from **2.91 ms to 544 µs**.
- **TENT Scattered KV Block RDMA Batch & Routing Hot-Path Optimization** ([PR #5992](https://github.com/kvcache-ai/Mooncake/pull/5992)): Eliminated per-request `cuPointerGetAttributes` queries via `BufferDesc` caching, reused `SegmentDesc` snapshots and `RouteHint` across batches, replaced 4 maps in `commitPreparedSubmit` with flat vectors, and rate-limited CQ timeout sweeps—cutting `submitTransfer` CPU overhead by **65%–67% (~3.0×)** and reaching **26.94 ms TTFT P50 / 3,133 tok/s** on 2-node 16×H20 Qwen3-32B (TP8 1P1D).
- **MetaX MACA C500 GPU Stack Adaptation** (6 PRs merged): Delivered `maca_transport` intra-node P2P (**63.85 GB/s** at 4 MiB), PG dual modes, and EP P2P fast path (**9.09 GB/s** 4-GPU dispatch+combine).
- **Rust Store Batched Zero-Copy APIs & PG Fault Recovery**: Added `batch_put_from` / `batch_get_into` / `batch_is_exist` (`batch_is_exist(64)` **26× faster**, merged) and `ConnectionPoller` degraded collective recovery.

---

## 4. Relax (RL Post-Training Framework)

**Repository**: [redai-studio/Relax](https://github.com/redai-studio/Relax) — Scalable Reinforcement Learning post-training framework.

- **Mooncake-TENT Zero-Copy Direct Weight Sync (DCS) & Tiered Hot-Standby** ([Issue #845](https://github.com/redai-studio/Relax/issues/845)): 0 extra staging VRAM without NCCL process-group rebuilds; achieved **394 GB/s** NVLink in-place write on 8×H20 for Qwen3-32B, **77.8×–130.8×** faster fault recovery than local NVMe, and 0 ms Actor stall.
- **Fully Async Elastic Rollout Seed Weight Cloning** ([PR #887](https://github.com/redai-studio/Relax/pull/887)): Extracted physical `cudaMalloc` segments via `memory_snapshot()` with **Span Coalescing**, moved liveness probing and MR warmup out of `_weight_sync_lock`, and built a three-state fallback state machine—achieving **96.6 GB/s** clone bandwidth on 2-node 16×H20 Qwen3.5-35B-A3B (71.9 GB) and cutting Actor publish lock wait by **6.1× (8.36 s → 1.37 s)**.

---

## 5. AReno (RL Post-Training & Multimodal / MTP Engine)

**Repository**: [inclusionAI/AReno](https://github.com/inclusionAI/AReno) — Fast, extensible toolkit for scaling RL post-training.

- **Multi-Token Prediction (MTP) Training Loss & Speculative Decoding** ([RFC Issue #545](https://github.com/inclusionAI/AReno/issues/545), [PR #550](https://github.com/inclusionAI/AReno/pull/550) merged, [PR #600](https://github.com/inclusionAI/AReno/pull/600)): Implemented MTP training loss and speculative decoding for `bailing_v3`, plus chunked recomputation of MTP loss logits to slash peak activation memory.
- **Opt-In LoRA-FA Activation Memory Reduction** ([PR #622](https://github.com/inclusionAI/AReno/pull/622), merged): Added Frozen-A LoRA support to significantly reduce adapter activation memory during fine-tuning.
- **MiniCPM-V 4.6 Multimodal RL & Checkpoint Resume** ([PR #455](https://github.com/inclusionAI/AReno/pull/455) & [PR #505](https://github.com/inclusionAI/AReno/pull/505), both merged): Delivered end-to-end image-to-text multimodal RL post-training and stateful resume support for MiniCPM-V 4.6.

---

## Additional Open-Source Highlights

- **Tencent-Hunyuan/UniRL** ([PR #528](https://github.com/Tencent-Hunyuan/UniRL/pull/528), merged): Fixed colocated SGLang + FSDP sleep memory release in Deep Research Agentic RL via `enable_memory_saver` + CPU weight backup (**1.46×** larger KV pool) with fail-closed memory contract checks and multi-turn rollout context budgeting (`mask_overflow_loss`).
- **Apache TVM & TileLang** ([apache/tvm](https://github.com/apache/tvm) · [tile-ai/TileLang](https://github.com/tile-ai/TileLang), merged): Relax/ONNX/TOPI 3D/5D operators, TVM-FFI alignment fixes, and TileLang `T.cumsum` `BufferRegion` support.
- **PaddlePaddle/GraphNet** (merged): `MultiDtypeGenerator` and Error-aware Speedup Score across 2.7K+ computation graphs.
