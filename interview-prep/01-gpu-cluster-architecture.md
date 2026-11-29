# AI Infrastructure System Design: Multi-Tenant GPU Cluster Architecture

## 1. Requirements & Capacity Back-of-the-Envelope
- **Workload Profile**: Mixed multi-tenant cluster running latency-sensitive 70B LLM inference (`TP=4`), synchronous `FSDP`/`ZeRO-3` fine-tuning jobs (`8x H100` gang-scheduled), and interactive notebooks/embeddings.
- **Availability & Isolation**: Zero noisy-neighbor GPU OOM crashes on production serving endpoints; strict tenant quotas and automatic fault isolation when PCIe, NVLink, or HBM ECC errors occur.
- **Scale Target**: 128 GPUs (`16x 8-GPU nodes`, 80 GB HBM3 each = `10.24 TB` cluster VRAM).
  - Production Serving Pool: 64 GPUs (`16` `TP=4` replicas)
  - Batch Training Pool (Spot + On-Demand): 48 GPUs (`6` `8-GPU` gang-scheduled islands)
  - Shared/MIG Dev & Embedding Pool: 16 GPUs partitioned into `7g`/`1g.10gb` MIG slices (`up to 112` isolated dev containers)

## 2. High-Level Control Plane & Topology

```mermaid
flowchart TB
    INGRESS["Tenant Job / Serving Submission"] --> KUEUE["Kueue v0.18+ LocalQueue -> ClusterQueue"]
    KUEUE -->|"DRA Quota Accounting + PriorityClass"| SCHED["Kubernetes 1.34+ Scheduler + DRA (resource.k8s.io/v1)"]
    SCHED --> SERVE["Serving Pool (TP=4 On-Demand, Unpreemptible)"]
    SCHED --> TRAIN["Training Pool (ComputeDomain + IMEX / EFAv3 Islands)"]
    SCHED --> MIG["Dev Pool (MIG 1g.10gb Hardware Slices)"]
    NPD["Node Problem Detector + DCGM Exporter"] -->|"XID 31/48/74/79/94/95/119/120/140 -> Taint NoSchedule"| KUEUE
```

## 3. GPU Sharing & Isolation Tradeoffs
| Mechanism | Sharing Boundary | Memory & Fault Isolation | When to Use | Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Full GPU Allocation** | 1 pod : >=1 GPU | Complete HBM + SM hardware isolation | Distributed training (`FSDP2`), `TP>=2` serving | Idle VRAM waste under low QPS |
| **MIG (Multi-Instance GPU)** | Hardware SM + crossbar partition (`1g.10gb`..`7g.80gb`) | Complete memory controller & ECC fault isolation | Small embedding models, Jupyter dev sandboxes | Static reconfiguration requires draining workloads |
| **MPS (Multi-Process Service)** | Concurrent CUDA kernels in shared context | Shared SM limits possible; shared fault domain | Trusted homogeneous microservices needing higher utilization | One illegal memory access or segfault crashes sibling processes |
| **Time-Slicing** | Software context switching | None (shared HBM allocation pool) | Low-cost CI smoke tests, staging replicas | Unbounded OOM collisions and unbounded tail latency spikes |

## 4. Deep Dive: Scheduling, DRA GA & Hardware Fault Triage
1. **Gang Scheduling & Preemption Prevention (Kueue v0.18+)**:
   - Distributed training jobs require `all-or-nothing` admission (`WaitForPodsReady` / Kueue `ProvisioningRequest` + DRA `ResourceClaimTemplate` quota accounting). Without gang scheduling, `Job A` grabs 4 GPUs and `Job B` grabs 4 GPUs on an 8-GPU node, deadlocking both infinitely while burning GPU-hours.
   - `PriorityClass` tiers (`serving-critical: 100000` > `training-prod: 50000` > `batch-research: 1000`) allow cluster-wide quota borrowing across idle queues while preempting only lower-priority batch jobs on demand spike.
2. **Dynamic Resource Allocation (DRA GA `resource.k8s.io/v1`) & Blackwell MNNVL**:
   - Standard Kubernetes `nvidia.com/gpu: 4` requests treat GPUs as fungible integers and cannot express NUMA locality, NVLink switch domain affinity, or RDMA NIC pairing (`1:1` GPU-to-EFAv3/Spectrum-X NIC).
   - **DRA (`resource.k8s.io/v1`, GA in K8s 1.34+)** uses `DeviceClass`, `ResourceClaim`, and `ResourceClaimTemplate` so multi-GPU pods receive GPUs attached to the same PCIe root complex / NVSwitch fabric (`900 GB/s` NVLink 4 on H100; `1.8 TB/s` NVLink 5 on B200/GB200) rather than crossing dual-socket UPI/xGMI links (`~40 GB/s`).
   - For multi-node Blackwell **GB200 NVL72** racks, the NVIDIA DRA Driver provisions `ComputeDomain` resources and **IMEX (Internode Memory Exchange)** channels so GPUs across compute trays form a unified Multi-Node NVLink (MNNVL) memory fabric.
3. **Host Network & Storage Throughput**:
   - `80 GB` model checkpoints loaded over `10 Gbps` TCP take `>64s` per pod cold-start (`640s` serialized across 10 replicas). Use `FSx for Lustre` or parallel S3 byte-range prefetch + host NVMe RAID-0 (`>6 GB/s`) with `run_as_non_root` IRSA credentials scoped to model prefixes.

## 5. 3 AM Production Failure Runbooks
- **Scenario A — Single-GPU Uncorrectable ECC / XID 48, 79, 95, 119/120, or 140**:
  - *Symptom*: Inference or training pod enters `CrashLoopBackOff` or hangs on NCCL collective; `dcgm-exporter` reports `DCGM_FI_DEV_XID_ERRORS` incrementing on `node-gpu-07`.
  - *Mitigation*: `Node Problem Detector` parses `/dev/kmsg`, attaches `NodeCondition GPUHealth=False`, triggers node taint `nvidia.com/gpu-unhealthy=true:NoSchedule`, drains active pods cleanly, and dispatches cloud provider instance replacement + `dcgmi diag -r 3` hardware diagnostics. Note `XID 94` (contained ECC) only requires workload restart and deferred GPU reset, whereas `XID 95` / `140` / `119` require node drain and reset.
- **Scenario B — Whole-Number Fractional GPU Spoof Attempt (`nvidia.com/gpu: 0.5`)**:
  - *Symptom*: Tenant bypasses quota limits or triggers device plugin crashes.
  - *Mitigation*: Cluster `ResourceQuota` + Admission policy enforcing `failRequestsGreaterThanOne: true` on MIG resources and denying fractional integer requests on non-sliced pools.

## 6. Follow-Up Interview Questions
- **Q**: Why do we use IRSA (`IAM Roles for Service Accounts`) instead of attaching broad S3 permissions to the EC2 node IAM role?
  - **A**: Every pod sharing the node shares the IMDS instance metadata role. A compromised tenant notebook could read production weight buckets or overwrite training checkpoints. IRSA binds OIDC JWT tokens per Kubernetes `ServiceAccount` to narrow bucket prefixes.
- **Q**: How do you prevent Kubernetes `Cluster Autoscaler` from scaling down a training node carrying volatile intermediate state or warm local NVMe model caches?
  - **A**: Annotate pods with `cluster-autoscaler.kubernetes.io/safe-to-evict: "false"` for gang-scheduled training jobs and configure PodDisruptionBudgets (`minAvailable`) on stateful serving caches.
