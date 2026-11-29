# AI Infrastructure System Design: LLM Serving Latency & Throughput Optimization

## 1. Execution Phases & Hardware Bottlenecks

```mermaid
flowchart TB
    PROMPT["Input Prompt (N tokens)"] --> PREFILL["Prefill Phase (Compute-Bound GEMM)"]
    PREFILL -->|"First Token Emitted (TTFT)"| DECODE["Decode Phase (HBM-Bandwidth Bound GEMV)"]
    DECODE -->|"Autoregressive Steps 1..M (TPOT)"| OUT["Streaming Output + KV Eviction"]
```

- **Prefill (Compute-Bound)**: Processes all $N$ input tokens in parallel via large matrix-matrix multiplications (`GEMM`). Saturated Tensor Cores dictate **Time to First Token (TTFT)**; arithmetic intensity scales linearly with prompt length.
- **Decode (Memory-Bandwidth Bound)**: Generates 1 token per forward pass (`GEMV`). At low batch sizes, GPU ALUs stall waiting to stream all model weights + KV cache from HBM (`~3.35 TB/s` on H100 SXM) into SRAM, dictating **Time Per Output Token (TPOT)** / **Inter-Token Latency (ITL)**.

## 2. Worked Capacity Math (`Llama-3.1-70B` on `H100-80GB`)
For Grouped-Query Attention (`80` layers, `8` KV heads, $d_{\text{head}} = 128$):

$$\text{Memory}_{\text{KV}} = 2 \times \text{layers} \times \text{heads}_{\text{kv}} \times d_{\text{head}} \times \text{seq len} \times \text{bytes/elem} \times \text{batch size}$$

- **Single-Token KV Footprint**:
  - `BF16` (`2 bytes`): $2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ B} = 320\text{ KiB/token}$ (`2.56 GiB` per 8K sequence).
  - `FP8` (`1 byte`): $160\text{ KiB/token}$ (`1.28 GiB` per 8K sequence) — doubles max concurrency.
- **Multi-GPU Sizing (`TP=4`, `4x H100-80GB = 320 GiB` total HBM)**:
  - `FP8` model weights (`~70.5B * 1 B`): `~65.7 GiB` across 4 GPUs (`~16.4 GiB/GPU`).
  - Leaving `10%` allocator headroom (`32 GiB`) and `~6 GiB` activation scratch leaves **`216.3 GiB`** for the KV cache pool -> supports **`~173` concurrent 8K sequences** (`batch = 173`) without swapping or eviction.

## 3. Core Scheduling, Memory & Serving Stack Algorithms
1. **vLLM V1 Engine / SGLang RadixAttention & HiCache**:
   - Traditional contiguous KV allocation wastes `60%-80%` of reserved VRAM on internal fragmentation (`max_seq_len` pre-allocation).
   - **PagedAttention (vLLM V1)** uses an isolated scheduler process, unified chunked prefill, and zero-overhead prefix caching across fixed `16`-token physical pages (`<4%` waste).
   - **RadixAttention + HiCache (SGLang)** maintains hash-indexed prefix radix trees across HBM, host DRAM, and NVMe/RDMA tiers—cutting TTFT on shared system prompts, tool schemas, and multi-turn agent histories.
2. **Continuous (Iteration-Level) Batching + Chunked Prefill**:
   - Instead of waiting for the longest sequence in a static batch to hit `<EOS>`, completed sequences leave after *every single decode step* and newly queued requests join immediately.
   - **Chunked Prefill** splits an `8192`-token prompt into `512`-token slices interleaved with ongoing decode batches so one huge RAG prompt does not freeze streaming ITL for all active users (`noisy-prefill head-of-line blocking`).
3. **EAGLE-3 Speculative Decoding & Blackwell `NVFP4`**:
   - **EAGLE-3** fuses multi-layer hidden states into a lightweight draft head to speculate 4-6 tokens per step verified in one target forward pass, boosting decode tok/s `2x-3x` at low concurrency without changing output distribution.
   - **NVFP4 (Blackwell B200/GB200)** cuts model weight footprint and HBM traffic `2x` below FP8 (`4x` below BF16), directly raising memory-bandwidth-bound decode speed.

## 4. Disaggregated Prefill-Decode, GAIE (`llm-d`) & Multi-LoRA
- **Prefill/Decode (P/D) Disaggregation (`NVIDIA Dynamo` + `NIXL` RDMA / `llm-d`)**: Mixed prefill and decode on one GPU forces conflicting batching objectives (`TP` for low TTFT vs large batch on `DP/EP` for cheap decode). Splitting into dedicated **Prefill Workers** (`compute-heavy`) that stream serialized KV blocks over NVLink/RDMA (`NIXL`) to **Decode Workers** (`bandwidth-heavy`) guarantees deterministic TPOT SLAs under bursty long-context traffic.
- **KV-Cache-Aware Routing (`Gateway API Inference Extension` / GAIE)**: Standard round-robin ingress breaks prefix cache locality. GAIE defines `InferencePool` and `InferenceModel` CRDs backed by an **Endpoint Picker (EPP)** that scores pods by active KV cache utilization, waiting queue depth, and prefix-hash affinity.
- **Multi-LoRA Multiplexing (`Punica` / `SGMV`)**: Serving 50 enterprise customer fine-tunes on separate full-weight pods costs 50x GPU clusters. Loading one shared frozen base model + dynamic `rank=16/64` adapter tensors pinned in CPU/GPU LRU cache (`--enable-lora`) lets heterogeneous tenants co-exist in the same continuous batch at `<1%` latency overhead.
- **Structured Outputs (`xgrammar` / FSM Token Masking)**: Compiles JSON Schema / Pydantic grammars into deterministic finite-state bitmasks applied to output logits on CPU overlapped with GPU execution, eliminating retries on malformed JSON tool calls.

## 5. Autoscaling & 3 AM Failure Playbooks
- **Why CPU/GPU Utilization Fails**: A GPU decoding `batch=1` still spins HBM at `95%` memory-controller duty cycle or `100%` polling wait without saturating Tensor Cores.
- **Primary Scaling Signal**: `vllm:num_requests_waiting > 5` (queue saturation).
- **Secondary Signal**: `vllm:gpu_cache_usage_perc > 0.85` (scale out before KV preemption forces costly prefix recomputation).
- **3 AM Failure — KV Cache Thrashing / `Preemption` Storm**:
  - *Symptom*: `vllm:num_preemptions_total` climbs while TPOT spikes from `25 ms` to `400 ms`.
  - *Root Cause*: Concurrency spike filled KV blocks; scheduler evicted active request KV states to CPU/recompute loop.
  - *Mitigation*: Enable `--kv-cache-dtype fp8`, cap `--max-num-batched-tokens`, route excess requests to spill pool, and verify prefix-cache hit rate metrics.
