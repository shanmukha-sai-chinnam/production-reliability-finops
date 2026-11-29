# Tutorial 01: Spot Preemption, XID/SDC Chaos Triage & Multi-Region Failover

This hands-on tutorial walks through fault-tolerant GPU training and resilient multi-region LLM serving across three progressive levels, ending with runnable chaos failure drills.

---

## End-to-End Fault-Tolerance Flow

```mermaid
flowchart TB
    IMDS["IMDSv2 120s Spot Notice"] --> NTH["spot-termination-handler.yaml (NTH v1.25)"]
    NTH --> SIG["SIGTERM Trap to Training Rank"]
    SIG --> CKPT["async_checkpoint_manager.py (Atomic fsync + SHA-256)"]
    CHAOS["XID / SDC / NCCL RAS Fault"] --> TRIAGE["straggler_detector.py (Quarantine or Drain)"]
    TRIAGE --> CKPT
    REQ["Inference Client Traffic"] --> ENVOY["multi-region-envoy-failover.yaml (Priority 0 / Priority 1)"]
    ENVOY -->|"Primary Healthy"| USEAST["us-east-1 Primary Pool"]
    ENVOY -->|"3x 5xx or Outlier Ejection"| USWEST["us-west-2 Failover Pool"]
```

---

## Level 1 (Basics): EC2 IMDSv2 120s Spot Notices & Emergency `fsync` Checkpointing

Spot instances deliver **60–70% GPU savings** (for example, `p5.48xlarge` Spot at `$19.50/hr` vs `$55.04/hr` on-demand in [finops/cost-per-token-calculator.py](../finops/cost-per-token-calculator.py)), at the cost of a **120-second preemption window**.

### 1.1 Why IMDSv2 Requires `hostNetwork: true`

AWS EC2 IMDSv2 enforces `http_put_response_hop_limit=1` by default so compromised containers cannot hop through bridge NAT to steal instance IAM credentials. In [spot/spot-termination-handler.yaml](../spot/spot-termination-handler.yaml):
- `hostNetwork: true` keeps the `PUT /latest/api/token` request within 1 IP hop.
- `terminationGracePeriodSeconds: 120` and `GRACE_PERIOD: "120"` align node draining with the EC2 2-minute window.
- Containers still enforce `runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, and `capabilities.drop: ["ALL"]`.

### 1.2 Optimal Checkpoint Cadence (Young-Daly Formula)

Checkpointing too frequently wastes training Goodput; checkpointing too rarely loses hours of GPU compute on preemption. [spot/async_checkpoint_manager.py](../spot/async_checkpoint_manager.py) implements `young_daly_checkpoint_interval(save_time_sec, mtbi_sec)`:

$$T_{\text{ckpt}} = \sqrt{2 \cdot T_{\text{save}} \cdot \text{MTBI}}$$

For a `15s` async snapshot on a cluster with a `4-hour` (`14400s`) Mean Time Between Interruptions, $T_{\text{ckpt}} \approx 657\text{s}$ (~11 minutes).

### 1.3 Atomic `fsync` + SHA-256 Checkpoints & Corrupt-Fallback Recovery

Never overwrite an existing checkpoint file directly—if `SIGKILL` lands mid-write, the only checkpoint becomes truncated JSON or half-written tensors. `AsyncCheckpointManager` performs:
1. Encode payload canonically via `JsonSha256Codec` and compute SHA-256 digest.
2. Write to a temporary file, call `flush()` + `os.fsync()`, and atomically swap via `os.replace()`.
3. Maintain `LATEST.json` pointing to the newest valid snapshot; on resume, `load_latest()` verifies SHA-256 and automatically falls back to the previous healthy checkpoint if the newest file is corrupted.

---

## Level 2 (Intermediate): XID, Silent Data Corruption (SDC) & NCCL RAS Straggler Triage

At 512+ GPUs, silent hardware degradation hurts throughput more than clean node crashes because a single slow or corrupted rank stalls every synchronous `AllReduce` barrier. See [docs/chaos-sdc-and-supply-chain.md](../docs/chaos-sdc-and-supply-chain.md) for the full fault reference.

### 2.1 Severity Classification in `spot/straggler_detector.py`

`evaluate_chaos_remediation()` in [spot/straggler_detector.py](../spot/straggler_detector.py) correlates four independent signals into deterministic actions (`healthy`, `restart_workload`, `cordon_and_drain`, `quarantine_hardware`):

| Signal | Threshold / Examples | Remediation Action |
| :--- | :--- | :--- |
| **Fatal NVIDIA XIDs** | `48` (DBE ECC), `74` (NVLink), `79` (PCIe off-bus), `95` (Uncontained ECC), `119/120` (GSP), `140` | `quarantine_hardware` |
| **Non-finite Gradients (SDC)** | `NaN` or `Inf` in `rank_grad_norms` | `quarantine_hardware` |
| **Degraded NCCL Bus Bandwidth** | `busbw < 0.70 * fleet_median` | `quarantine_hardware` |
| **Step Latency Straggler / NCCL RAS** | `step_ms > 1.25 * fleet_median` or mismatched NCCL collective counts | `cordon_and_drain` |
| **Contained XIDs** | `31` (MMU page fault), `43` (context reset), `63/64` (row remap), `94` (contained ECC) | `restart_workload` |

### 2.2 Why Fleet-Median Beats Static Thresholds

Fixed millisecond thresholds break whenever sequence length, micro-batch size, or model parallelism changes. Comparing each rank against `statistics.median(...)` across the active job fleet isolates slow thermal-throttled GPUs or flapping RoCE/NVLink ports immediately without false alarms on workload shifts.

---

## Level 3 (Advanced): Multi-Region Envoy Circuit-Breaker Failover & Panic Threshold Recovery

When an entire availability zone or region degrades (LLM backend 5xx burst or KV-cache exhaustion stalling TTFT), traffic must shift to a secondary region without flapping or triggering Envoy panic mode.

### 3.1 Disabling Envoy `healthy_panic_threshold`

By default, Envoy enters **panic mode** when fewer than 50% of endpoints in a priority group are healthy, routing blindly to broken hosts instead of spilling to `Priority 1`. In [failover/multi-region-envoy-failover.yaml](../failover/multi-region-envoy-failover.yaml):
- `common_lb_config.healthy_panic_threshold.value: 0.0` disables panic mode so 100% ejection of `Priority 0` (`us-east-1`) cleanly spills all traffic to `Priority 1` (`us-west-2`).
- `outlier_detection` ejects after `consecutive_5xx: 3` with `base_ejection_time: 30s` and `max_ejection_time: 120s`.
- Active HTTP probes hit `/health` every `5s` (`unhealthy_threshold: 2`, `healthy_threshold: 3`).

### 3.2 EWMA Latency & Exponential-Backoff Recovery

[failover/health_probe_router.py](../failover/health_probe_router.py) models the control-plane counterpart with `MultiRegionRouter` and `CircuitBreakerPolicy`:
- Tracks exponentially weighted moving average (`ewma_alpha=0.5`) P95 latency so a region exceeding `max_p95_ms=1500.0` is bypassed even before hard TCP failures occur.
- Applies linear/exponential ejection backoff (`ejection_sec * times_ejected`, capped at `max_ejection_sec`) so flapping regions do not immediately receive 100% traffic on their first probe success.

---

## Chaos Failure Drills

Run these exercises locally from the repository root to verify each defense layer.

### Drill 1: Simulate Spot IMDSv2 Notice + `SIGTERM` Emergency Checkpoint + Corrupt Fallback

```bash
python3 - <<'PY'
import json, tempfile, threading
from pathlib import Path
from spot.async_checkpoint_manager import AsyncCheckpointManager, ImdsSpotMonitor

def fake_imds(url, method, headers, timeout):
    if method == "PUT":
        return 200, "imds-session-token"
    if "spot/instance-action" in url:
        return 200, json.dumps({"action": "terminate", "time": "2026-12-18T12:00:00Z"})
    return 404, ""

with tempfile.TemporaryDirectory() as tmp:
    mgr = AsyncCheckpointManager(Path(tmp))
    monitor = ImdsSpotMonitor(mgr.preemption_event, requester=fake_imds)
    notice = monitor.poll_once()
    assert notice is not None and mgr.preemption_event.is_set()

    mgr.save_async(step=100, epoch=1, loss=1.42, weights={"w": [1.0]}, reason="periodic")
    meta2 = mgr.save_async(step=120, epoch=1, loss=1.35, weights={"w": [2.0]}, reason="imds_spot_notice")
    # Corrupt newest checkpoint on disk to test automatic fallback
    Path(meta2.path).write_text("{corrupt-json")
    recovered = mgr.load_latest()
    assert recovered["step"] == 100
    print("Drill 1 passed: fell back cleanly to verified step", recovered["step"])
PY
```

### Drill 2: Inject XID 74 + SDC NaN Gradient and Verify Quarantine Decision

```bash
python3 - <<'PY'
from spot.straggler_detector import evaluate_chaos_remediation

report = evaluate_chaos_remediation(
    step_durations_ms={0: 410.0, 1: 412.0, 2: 680.0, 3: 415.0},
    nccl_busbw_gbps={0: 360.0, 1: 358.0, 2: 120.0, 3: 362.0},
    rank_xids={2: [74]},
    rank_grad_norms={0: 1.1, 1: 1.05, 2: float("nan"), 3: 1.08},
    nccl_ras_collective_counts={0: 512, 1: 512, 2: 509, 3: 512},
)
assert report.action == "quarantine_hardware"
print("Drill 2 passed:", report.action, report.reasons)
PY
```

### Drill 3: Trigger Multi-Region Circuit Breaker Ejection and Backoff Recovery

```bash
python3 - <<'PY'
from failover.health_probe_router import MultiRegionRouter, RegionEndpoint

router = MultiRegionRouter(
    [RegionEndpoint("us-east-1", priority=0), RegionEndpoint("us-west-2", priority=1)],
    failure_threshold=2,
    ejection_sec=30.0,
)
router.record_outcome("us-east-1", success=False, latency_ms=2200.0, now=10.0)
router.record_outcome("us-east-1", success=False, latency_ms=2400.0, now=11.0)
assert router.select_region(now=15.0).name == "us-west-2"
router.record_outcome("us-east-1", success=True, latency_ms=95.0, now=45.0)
assert router.select_region(now=45.0).name == "us-east-1"
print("Drill 3 passed: ejected to us-west-2 during outage and recovered us-east-1 after backoff")
PY
```

---

## Next Steps

Continue to [Tutorial 02: Agent Sandbox, OTel Eval Gates & FinOps Auditing](02-agent-sandbox-otel-evals-finops.md) or review [Interview Prep 04 — Fault Tolerance & FinOps Design](../interview-prep/04-fault-tolerance-finops-design.md).
