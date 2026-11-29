"""Distributed GPU rank straggler, NCCL RAS, XID fault & SDC remediation detector."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

# NVIDIA XID severity tiers for Hopper / Blackwell GPU fleets.
FATAL_DRAIN_XIDS: dict[int, str] = {
    48: "DBE uncorrectable ECC memory error",
    74: "NVLink physical link / fabric error",
    79: "GPU fallen off PCIe bus",
    95: "Uncontained ECC memory error",
    119: "GSP RPC timeout",
    120: "GSP fatal firmware/hardware error",
    140: "Unrecovered ECC hardware error",
}

CONTAINED_RESTART_XIDS: dict[int, str] = {
    31: "GPU memory MMU page fault",
    43: "GPU stopped processing / context reset",
    63: "ECC row remapping pending reset",
    64: "ECC row remapping failure",
    94: "Contained ECC memory error",
}


@dataclass(frozen=True)
class StragglerReport:
    fleet_median_ms: float
    straggler_ranks: list[int]
    degraded_bw_ranks: list[int]
    max_slowdown_ratio: float
    healthy: bool


@dataclass(frozen=True)
class ChaosRemediationReport:
    action: str  # "healthy" | "restart_workload" | "cordon_and_drain" | "quarantine_hardware"
    straggler_report: StragglerReport
    fatal_xids: dict[int, list[int]]
    contained_xids: dict[int, list[int]]
    sdc_nan_ranks: list[int]
    ras_mismatched_ranks: list[int]
    reasons: list[str]


def detect_straggler_ranks(
    step_durations_ms: dict[int, float],
    nccl_busbw_gbps: dict[int, float] | None = None,
    threshold_ratio: float = 1.25,
    min_busbw_ratio: float = 0.70,
) -> StragglerReport:
    """Identify slow compute ranks or degraded NVLink/RoCE links via fleet-median comparison."""
    if not step_durations_ms:
        raise ValueError("step_durations_ms must contain at least one rank")
    if threshold_ratio <= 1.0:
        raise ValueError("threshold_ratio must exceed 1.0")

    durations = list(step_durations_ms.values())
    fleet_median_ms = float(statistics.median(durations))
    if fleet_median_ms <= 0.0:
        raise ValueError("fleet median step duration must be positive")

    straggler_ranks = sorted(
        rank for rank, ms in step_durations_ms.items() if (ms / fleet_median_ms) > threshold_ratio
    )
    max_slowdown_ratio = round(max(ms / fleet_median_ms for ms in durations), 3)

    degraded_bw_ranks: list[int] = []
    if nccl_busbw_gbps:
        median_bw = float(statistics.median(nccl_busbw_gbps.values()))
        if median_bw > 0.0:
            degraded_bw_ranks = sorted(
                rank for rank, bw in nccl_busbw_gbps.items() if (bw / median_bw) < min_busbw_ratio
            )

    healthy = len(straggler_ranks) == 0 and len(degraded_bw_ranks) == 0
    return StragglerReport(
        fleet_median_ms=round(fleet_median_ms, 2),
        straggler_ranks=straggler_ranks,
        degraded_bw_ranks=degraded_bw_ranks,
        max_slowdown_ratio=max_slowdown_ratio,
        healthy=healthy,
    )


def evaluate_chaos_remediation(
    step_durations_ms: dict[int, float],
    nccl_busbw_gbps: dict[int, float] | None = None,
    rank_xids: dict[int, list[int]] | None = None,
    rank_grad_norms: dict[int, float] | None = None,
    nccl_ras_collective_counts: dict[int, int] | None = None,
    threshold_ratio: float = 1.25,
    min_busbw_ratio: float = 0.70,
) -> ChaosRemediationReport:
    """Correlate straggler latency, NCCL RAS collective counts, XIDs, and NaN/Inf SDC signals."""
    straggler_rep = detect_straggler_ranks(
        step_durations_ms=step_durations_ms,
        nccl_busbw_gbps=nccl_busbw_gbps,
        threshold_ratio=threshold_ratio,
        min_busbw_ratio=min_busbw_ratio,
    )

    fatal_xids: dict[int, list[int]] = {}
    contained_xids: dict[int, list[int]] = {}
    if rank_xids:
        for rank, codes in sorted(rank_xids.items()):
            fatal = [c for c in codes if c in FATAL_DRAIN_XIDS]
            contained = [c for c in codes if c in CONTAINED_RESTART_XIDS]
            if fatal:
                fatal_xids[rank] = fatal
            if contained:
                contained_xids[rank] = contained

    sdc_nan_ranks: list[int] = []
    if rank_grad_norms:
        sdc_nan_ranks = sorted(
            rank for rank, val in rank_grad_norms.items() if not math.isfinite(val)
        )

    ras_mismatched_ranks: list[int] = []
    if nccl_ras_collective_counts:
        median_coll = statistics.median(nccl_ras_collective_counts.values())
        ras_mismatched_ranks = sorted(
            rank for rank, cnt in nccl_ras_collective_counts.items() if cnt != median_coll
        )

    reasons: list[str] = []
    if fatal_xids:
        reasons.append(f"fatal_xids:{fatal_xids}")
    if sdc_nan_ranks:
        reasons.append(f"sdc_nonfinite_gradients:{sdc_nan_ranks}")
    if straggler_rep.degraded_bw_ranks:
        reasons.append(f"nccl_degraded_busbw:{straggler_rep.degraded_bw_ranks}")
    if ras_mismatched_ranks:
        reasons.append(f"nccl_ras_collective_mismatch:{ras_mismatched_ranks}")
    if straggler_rep.straggler_ranks:
        reasons.append(f"straggler_step_latency:{straggler_rep.straggler_ranks}")
    if contained_xids:
        reasons.append(f"contained_xids:{contained_xids}")

    if fatal_xids or sdc_nan_ranks or straggler_rep.degraded_bw_ranks:
        action = "quarantine_hardware"
    elif ras_mismatched_ranks or straggler_rep.straggler_ranks:
        action = "cordon_and_drain"
    elif contained_xids:
        action = "restart_workload"
    else:
        action = "healthy"

    return ChaosRemediationReport(
        action=action,
        straggler_report=straggler_rep,
        fatal_xids=fatal_xids,
        contained_xids=contained_xids,
        sdc_nan_ranks=sdc_nan_ranks,
        ras_mismatched_ranks=ras_mismatched_ranks,
        reasons=reasons,
    )
