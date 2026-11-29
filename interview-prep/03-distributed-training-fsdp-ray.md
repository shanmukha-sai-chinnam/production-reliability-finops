# AI Infrastructure System Design: Distributed Training & Data Pipeline Engineering

## 1. Distributed Parallelism Taxonomy (N-D Parallelism & FSDP2)
- **DDP (Distributed Data Parallel)**: Replicates full model parameters, gradients (`BF16`), and AdamW optimizer states (`FP32` master weights + momentum + variance) on every GPU. Syncs gradients via Ring/Tree `AllReduce`.
  - Memory for `7B` dense model in mixed precision (`16 bytes/param`): **`~112 GB`** before activations — cannot fit on a single `80 GB` H100!
- **PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`, `DTensor`, `DeviceMesh`)**:
  - Replaces legacy FSDP1 `FlatParameter` wrappers with per-parameter `DTensor` sharding over an N-D `DeviceMesh` (`DP x TP x CP x EP`), enabling composable **TorchTitan** N-D parallelism, clean `torch.compile` graph capture, and **FP8 / MXFP8** mixed-precision communication/compute.
  - Shards model parameters, gradients, and optimizer states evenly across $N$ data-parallel ranks (`16 / N bytes/param` static footprint), issuing on-demand `AllGather` before forward/backward layers and `ReduceScatter` afterward, overlapped on separate CUDA streams.
- **Tensor & Context Parallelism (`TP` + `CP`)**: `TP` splits individual `MLP` (`ColumnParallel` -> `RowParallel`) and Attention heads across NVLink-connected GPUs within a node (`TP <= 8`). **Context Parallelism (`CP` / Ring Attention + `FlexAttention`)** shards long sequences (`128K+`) across GPUs so KV activations scale horizontally.
- **Pipeline & Expert Parallelism (`PP` + `EP`)**: `PP` assigns contiguous layer blocks across nodes with `1F1B` / Zero-Bubble schedules; `EP` routes Mixture-of-Experts (`MoE`) tokens across distributed expert ranks via `AllToAll`.

## 2. Worked Memory Footprint (`70.5B` Parameter Model across `64x H100`)
Using `TP=8` (intra-node NVLink) x `DP=8` (`FSDP2` inter-node EFA/IB):
- **Full-Parameter SFT (`16 bytes/param`)**: $\frac{70.55\text{B} \times 16}{64} = 17.6\text{ GiB/GPU}$ static weights/states, leaving `>55 GiB/GPU` for activations + FlashAttention buffers.
- **QLoRA (`NF4` Base + `BF16` Adapters on `1%` trainable weights)**:
  - Frozen `4-bit` base sharded or replicated per TP group: `0.55 bytes/param` (`~4.8 GiB/GPU` across `TP=8`).
  - Trainable adapter states (`16 bytes/param` on `0.7B` adapter params): `~0.18 GiB/GPU` across 64 ranks.
  - Activation checkpointing bounds residual sequence memory cleanly under `20 GiB/GPU`.
- **Post-Training RL (`VeRL` + `GRPO` / `RLVR`)**: Group Relative Policy Optimization (`GRPO`) replaces the separate PPO critic network with group-normalized verifiable rewards (`RLVR` for math/code execution), cutting policy/value VRAM overhead in half while decoupling rollout vLLM actors from FSDP2 trainer actors over **KubeRay v1.2+ (`/dev/shm` Plasma)**.

## 3. Data Pipeline Architecture & Curation Guarantees

```mermaid
flowchart TB
    RAW["Raw Multi-Source Corpora (S3)"] --> CLEAN["PII Redaction + Toxicity + Quality Filter"]
    CLEAN --> EXACT["SHA-256 Exact Document Dedup"]
    EXACT --> FUZZY["MinHash (64 perms) + LSH (16 bands) Fuzzy Dedup"]
    FUZZY --> DECONTAM["13-Gram Eval Decontamination (MMLU/GSM8K/HumanEval)"]
    DECONTAM --> SHARD["Sequence Packing + Parquet/WebDataset Shards"]
    SHARD --> RAY["KubeRay v1.2+ Train Workers -> FSDP2 -> Sigstore / S3 Registry"]
```

- **Why Exact + Fuzzy Deduplication Matters**: Web scrapes repeat boilerplate headers, licenses, and SEO spam dozens of times. Duplicated samples cause rapid memorization and degrade validation loss scaling laws. `64`-permutation MinHash split into `16` LSH bands (`4` rows/band) yields candidate Jaccard similarity detection around $t \approx (1/16)^{1/4} = 0.50$ without $O(N^2)$ comparisons.
- **Sequence Packing (`FlashAttention varlen`)**: Instead of padding short `200`-token chats up to `4096` (wasting `95%` FLOPs on `<PAD>` tokens), pack multiple examples into contiguous `4096`-token tensors separated by `cu_seqlens` document boundary masks so cross-document attention leakage is mathematically impossible.
- **Benchmark Decontamination**: Strip punctuation/whitespace and match `n-grams` (`n >= 13`) against held-out eval benchmarks before writing training shards.

## 4. Async Checkpointing, NCCL RAS & 3 AM Triage
- **Checkpointing Bottleneck**: Synchronously writing `140 GB` of sharded `safetensors` + optimizer states to S3 inside a training step stalls all 64 H100s (`~$440/hr` idle burn).
- **2-Phase Async Checkpointing**:
  1. D2H snapshot (`cudaMemcpyAsync` to pinned host RAM, `<1.5s`).
  2. Background process streams host chunks via `boto3` multipart upload to MinIO/S3 while GPU workers resume step $t+1$.
- **3 AM Failure — NCCL Hang / Watchdog Timeout**:
  - *Symptom*: Training throughput drops to `0%` GPU utilization, followed by `NCCL WARN Watchdog caught collective operation timeout`.
  - *Diagnostic*: Keep `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` and **NCCL 2.24+ RAS (`NCCL_RAS_ENABLE=1`, `localhost:28028`)** active. Query `echo "STATUS" | nc localhost 28028` (`ncclras`) or PyTorch Flight Recorder to pinpoint the exact rank with mismatched collective counts, inspect `nccl-tests` `all_reduce_perf` busbw (`~360+ GB/s` intra-node H100 vs degraded `<150 GB/s`), and quarantine the lagging node before restarting via Ray elastic workers.
