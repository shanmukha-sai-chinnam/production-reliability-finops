# AI Infrastructure System Design: Fault Tolerance, Multi-Region Failover & FinOps

## 1. Preemptible Spot Training Architecture & Expected Value Math
Spot GPUs (`60%-75%` discount over On-Demand) reclaim capacity asynchronously with short OS preemption warnings (`120s` AWS EC2 IMDSv2 ITN, `30s` GCP, Kubernetes `SIGTERM` grace window).

```mermaid
flowchart TB
    SPOT["EC2 IMDSv2 Spot Notice (120s) / SIGTERM"] --> HANDLER["aws-node-termination-handler v1.25 (hostNetwork)"]
    HANDLER --> DRAIN["Preemption Event -> Host-Pinned Snapshot"]
    DRAIN --> S3["Multipart Async Upload (Model + Optimizer + RNG + Step)"]
    S3 -->|"Under 30s Budget"| RESUME["Warm Standby Node Restores Verified SHA-256 Step N"]
```

- **IMDSv2 Hop-Limit Constraint**: With EC2 IMDSv2 enforced (`http-put-response-hop-limit=1`), `aws-node-termination-handler` must run with `hostNetwork: true` to acquire the session token (`PUT /latest/api/token`) and poll `/latest/meta-data/spot/instance-action` (`spot/async_checkpoint_manager.py`).
- **Capacity Selection Heuristic**: Suppose `8x H100` (`p5.48xlarge`) On-Demand costs `$55.04/hr` and Spot costs `$19.50/hr` with mean-time-between-interruptions (`MTBI`) of `8 hrs` and checkpoint restart + warmup overhead of `6 min` (`0.1 hr`):
  - Effective Spot cost per useful compute hour = $\$19.50 \times \frac{8}{8 - 0.1} = \$19.75/\text{hr}$ -> **`~64%` net savings**.
  - At `MTBI = 45 min` with `15 min` synchronous un-pipelined checkpoint overhead, checkpoint waste dominates; **checkpoint interval** should follow Young/Daly optimal cadence $T_{\text{ckpt}} \approx \sqrt{2 \cdot T_{\text{save}} \cdot \text{MTBI}}$.
- **Deterministic Resume Invariants**: Persist RNG states (`torch.random`, `cuda`, `numpy`), dataloader shard cursor (`epoch`, `batch_idx`), and atomic `LATEST.json` manifest with `fsync` only *after* all rank files commit with valid SHA-256 digests so partial uploads never corrupt recovery.

## 2. Silent Data Corruption (SDC), XIDs & NCCL RAS Straggler Quarantine
- Hardware degradation on `100+` GPU fleets is rarely clean crashes; cosmic-ray flips, thermal throttling (`>83C`), GSP firmware timeouts (`XID 119/120`), or flapping optical transceivers cause a single rank to drop PCIe Gen5 -> Gen3 or emit `NaN` activations.
- **Detection Pipeline (`spot/straggler_detector.py`)**:
  1. Compare per-rank iteration time against fleet median (`>1.25x` triggers straggler alert).
  2. Compare `AllReduce` bus bandwidth against peers (`<70%` flags degraded NVLink/RoCE path) and query **NCCL 2.24+ RAS (`localhost:28028`)** for collective count disagreements.
  3. Classify XID severity (`XID 94` contained -> restart workload; `XID 48/74/79/95/119/120/140` or `NaN` gradient SDC -> cordon, drain, and trigger `dcgmi diag -r 3`).

## 3. Multi-Region Active-Passive Inference Failover
- **Problem**: A single cloud region runs out of `H100`/`B200` capacity during regional outages or AZ network partitions.
- **Design (`failover/multi-region-envoy-failover.yaml` & `failover/health_probe_router.py`)**:
  - Edge Envoy gateway disables `healthy_panic_threshold` (`0.0`) so 100% Priority 0 ejection routes cleanly to Priority 1 (`us-west-2`), combining active `/health` probes with passive EWMA latency and exponential-backoff outlier ejection (`base_ejection_time: 30s`, `max_ejection_time: 120s`).
  - Weights and LoRA artifacts replicate asynchronously across regional S3 buckets so cold failover nodes pull from local-region storage (`~10 Gbps+` intra-region vs slow cross-region egress).

## 4. FinOps: NVFP4 Token Unit Economics & OpenCost GPU Chargebacks
$$\text{Cost per 1M Tokens} = \frac{\text{Hourly GPU Rate}}{\text{Effective Throughput (tok/s)} \times 3600 \times \text{Duty Cycle Utilization}} \times 10^6$$

| Hardware Tier (2026 AWS Baseline) | Hourly Rate (Est.) | Realistic Batch Throughput | Effective @ 70% Duty Cycle | Cost / 1M Tokens |
| :--- | :--- | :--- | :--- | :--- |
| **1x A10G (`g5.2xlarge` Spot)** | `$0.52/hr` | `124 tok/s` (`FP8`) | `86.5 tok/s` (`0.31M tok/hr`) | **`$1.67 / 1M`** |
| **8x H100 (`p5.48xlarge` Spot)** | `$19.50/hr` | `6,840 tok/s` (`FP8`) | `4,788 tok/s` (`17.24M tok/hr`) | **`$1.13 / 1M`** |
| **8x H200 (`p5e.48xlarge` Block)** | `$54.92/hr` | `9,120 tok/s` (`FP8`) | `6,384 tok/s` (`22.98M tok/hr`) | **`$2.39 / 1M`** |
| **8x B200 (`p6-b200.48xlarge`)** | `$113.67/hr` | `25,760 tok/s` (`NVFP4`) | `18,032 tok/s` (`64.92M tok/hr`) | **`$1.75 / 1M`** |
| **8x GB200 NVL72 Slice (`p6e-gb200`)** | `$84.64/hr` | `30,240 tok/s` (`NVFP4`) | `21,168 tok/s` (`76.20M tok/hr`) | **`$1.11 / 1M`** |

- **Pod-Level GPU Chargebacks (`finops/opencost-values.yaml`)**: Pair **OpenCost** (`customPricing.costModel.GPU`) with Prometheus scraping `DCGM_FI_DEV_GPU_UTIL` and pod labels (`ai.infra/team`, `ai.infra/tenant`) to attribute idle vs active GPU spend per tenant.
- **Engineering Levers to Halve Serving Spend**:
  1. **Duty-Cycle Consolidation**: Autoscale idle replicas to zero or consolidate off-peak tenants via MIG (`15%` -> `70%` utilization cuts unit token cost `4.6x`).
  2. **Blackwell NVFP4 + Prefix Caching**: Hardware `NVFP4` Tensor Cores on `B200`/`GB200` push `2.8x` throughput over FP16 while doubling KV concurrency.
  3. **Cascaded Model Routing**: Route classification/extraction prompts to small quantized models, reserving large `TP=4/8` pools strictly for complex reasoning steps.
