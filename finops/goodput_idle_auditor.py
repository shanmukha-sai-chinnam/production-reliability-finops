#!/usr/bin/env python3
"""Cluster FinOps Auditor: Goodput/MFU, Cached-Token Savings & Idle-GPU Right-Sizing.

Audits GPU workloads for effective Goodput/MFU, separates uncached vs
`cache_read.input_tokens` prompt savings, and detects idle or VRAM-fragmented
GPUs (`GPU_UTIL < 15%` or low VRAM occupancy) with MIG / HAMi / time-slicing actions.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MIG_CAPABLE_PREFIXES = ("A100", "H100", "H200", "B200", "GB200")


@dataclass(frozen=True)
class WorkloadTelemetry:
    workload_id: str
    namespace: str
    gpu_type: str
    gpu_count: int
    hourly_cost_per_gpu_usd: float
    gpu_util_pct: float
    vram_used_gb: float
    vram_total_gb: float
    achieved_tflops: float
    peak_tflops: float
    productive_time_ratio: float = 1.0
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0
    uncached_input_cost_per_1m_usd: float = 0.20
    cached_input_cost_per_1m_usd: float = 0.02
    output_cost_per_1m_usd: float = 0.80
    workload_kind: str = "serving"


@dataclass(frozen=True)
class TokenCostBreakdown:
    input_tokens: int
    uncached_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int
    cache_hit_ratio: float
    uncached_baseline_cost_usd: float
    actual_cost_usd: float
    cache_savings_usd: float


@dataclass(frozen=True)
class RightSizingRecommendation:
    strategy: str  # "none" | "mig" | "hami_fractional_vgpu" | "time_slicing"
    target_profile: str
    rationale: str
    estimated_hourly_savings_usd: float


@dataclass(frozen=True)
class WorkloadAuditFinding:
    workload_id: str
    namespace: str
    gpu_type: str
    gpu_count: int
    hourly_spend_usd: float
    raw_mfu: float
    goodput_mfu: float
    gpu_util_pct: float
    vram_occupancy_ratio: float
    idle_gpu_detected: bool
    fragmented_vram_detected: bool
    low_goodput_detected: bool
    token_costs: TokenCostBreakdown
    recommendation: RightSizingRecommendation


@dataclass(frozen=True)
class ClusterAuditReport:
    total_workloads: int
    idle_or_fragmented_workloads: int
    low_goodput_workloads: int
    total_hourly_gpu_spend_usd: float
    estimated_hourly_savings_usd: float
    total_uncached_baseline_token_cost_usd: float
    total_actual_token_cost_usd: float
    total_cache_savings_usd: float
    findings: list[WorkloadAuditFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_cached_token_savings(workload: WorkloadTelemetry) -> TokenCostBreakdown:
    """Separate uncached prompt tokens from `cache_read.input_tokens` and compute savings."""
    if workload.input_tokens < 0 or workload.cache_read_input_tokens < 0 or workload.output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if workload.cache_read_input_tokens > workload.input_tokens:
        raise ValueError("cache_read_input_tokens cannot exceed input_tokens")

    cached = workload.cache_read_input_tokens
    uncached = workload.input_tokens - cached
    hit_ratio = (cached / workload.input_tokens) if workload.input_tokens > 0 else 0.0

    baseline_cost = (
        (workload.input_tokens * workload.uncached_input_cost_per_1m_usd)
        + (workload.output_tokens * workload.output_cost_per_1m_usd)
    ) / 1_000_000.0
    actual_cost = (
        (uncached * workload.uncached_input_cost_per_1m_usd)
        + (cached * workload.cached_input_cost_per_1m_usd)
        + (workload.output_tokens * workload.output_cost_per_1m_usd)
    ) / 1_000_000.0
    savings = max(0.0, baseline_cost - actual_cost)

    return TokenCostBreakdown(
        input_tokens=workload.input_tokens,
        uncached_input_tokens=uncached,
        cache_read_input_tokens=cached,
        output_tokens=workload.output_tokens,
        cache_hit_ratio=round(hit_ratio, 4),
        uncached_baseline_cost_usd=round(baseline_cost, 6),
        actual_cost_usd=round(actual_cost, 6),
        cache_savings_usd=round(savings, 6),
    )


def _supports_mig(gpu_type: str) -> bool:
    upper = gpu_type.upper()
    return any(upper.startswith(prefix) for prefix in MIG_CAPABLE_PREFIXES)


def _recommend_right_sizing(
    workload: WorkloadTelemetry,
    *,
    is_idle: bool,
    is_fragmented: bool,
    vram_occupancy: float,
    hourly_spend: float,
) -> RightSizingRecommendation:
    if not (is_idle or is_fragmented):
        return RightSizingRecommendation(
            strategy="none",
            target_profile=f"{workload.gpu_count}x {workload.gpu_type}",
            rationale="Healthy GPU utilization and VRAM occupancy; keep current allocation.",
            estimated_hourly_savings_usd=0.0,
        )

    per_gpu_vram_used = workload.vram_used_gb / max(1, workload.gpu_count)
    per_gpu_vram_total = workload.vram_total_gb / max(1, workload.gpu_count)

    if workload.workload_kind == "interactive" and is_idle:
        savings = round(hourly_spend * 0.70, 4)
        return RightSizingRecommendation(
            strategy="time_slicing",
            target_profile="4x GPU time-slicing replicas per device",
            rationale=(
                f"Interactive workload GPU_UTIL={workload.gpu_util_pct:.1f}% (<15%); "
                "enable NVIDIA GPU time-slicing to share across 4 bursty tenants."
            ),
            estimated_hourly_savings_usd=savings,
        )

    if _supports_mig(workload.gpu_type):
        if per_gpu_vram_used <= max(10.0, per_gpu_vram_total * 0.125):
            mig_profile = "1g.10gb" if per_gpu_vram_total <= 80.0 else "1g.18gb"
            fraction = 1.0 / 7.0
        elif per_gpu_vram_used <= max(20.0, per_gpu_vram_total * 0.25):
            mig_profile = "2g.20gb" if per_gpu_vram_total <= 80.0 else "2g.35gb"
            fraction = 2.0 / 7.0
        else:
            mig_profile = "3g.40gb" if per_gpu_vram_total <= 80.0 else "3g.71gb"
            fraction = 3.0 / 7.0

        savings = round(hourly_spend * (1.0 - fraction), 4)
        return RightSizingRecommendation(
            strategy="mig",
            target_profile=f"nvidia.com/mig-{mig_profile}",
            rationale=(
                f"Idle/under-occupied MIG-capable {workload.gpu_type} "
                f"(util={workload.gpu_util_pct:.1f}%, vram={vram_occupancy * 100:.1f}%); "
                f"partition into MIG {mig_profile} for hardware-isolated multi-tenancy."
            ),
            estimated_hourly_savings_usd=savings,
        )

    mem_mib = max(2048, round(per_gpu_vram_used * 1024.0 * 1.25))
    cores_pct = max(15, min(50, round(max(workload.gpu_util_pct, 10.0) * 1.5)))
    retained_fraction = max(cores_pct / 100.0, min(0.5, vram_occupancy * 1.25))
    savings = round(max(0.0, hourly_spend * (1.0 - retained_fraction)), 4)
    return RightSizingRecommendation(
        strategy="hami_fractional_vgpu",
        target_profile=f"nvidia.com/gpumem={mem_mib}Mi, nvidia.com/gpucores={cores_pct}%",
        rationale=(
            f"Non-MIG {workload.gpu_type} with util={workload.gpu_util_pct:.1f}% and "
            f"vram={vram_occupancy * 100:.1f}%; right-size with HAMi fractional vGPU quotas."
        ),
        estimated_hourly_savings_usd=savings,
    )


class GoodputIdleAuditor:
    """Audits GPU workloads for Goodput/MFU, cache-read savings, and idle/fragmented GPUs."""

    def __init__(
        self,
        *,
        idle_util_threshold_pct: float = 15.0,
        min_vram_occupancy_ratio: float = 0.25,
        min_goodput_mfu: float = 0.35,
    ) -> None:
        self.idle_util_threshold_pct = idle_util_threshold_pct
        self.min_vram_occupancy_ratio = min_vram_occupancy_ratio
        self.min_goodput_mfu = min_goodput_mfu

    def audit_workload(self, workload: WorkloadTelemetry) -> WorkloadAuditFinding:
        if workload.gpu_count <= 0 or workload.vram_total_gb <= 0 or workload.peak_tflops <= 0:
            raise ValueError("gpu_count, vram_total_gb, and peak_tflops must be positive")
        if not (0.0 <= workload.productive_time_ratio <= 1.0):
            raise ValueError("productive_time_ratio must be in [0.0, 1.0]")

        hourly_spend = round(workload.gpu_count * workload.hourly_cost_per_gpu_usd, 4)
        raw_mfu = max(0.0, workload.achieved_tflops / workload.peak_tflops)
        goodput_mfu = raw_mfu * workload.productive_time_ratio
        vram_occupancy = max(0.0, min(1.0, workload.vram_used_gb / workload.vram_total_gb))

        is_idle = workload.gpu_util_pct < self.idle_util_threshold_pct
        is_fragmented = vram_occupancy < self.min_vram_occupancy_ratio
        low_goodput = goodput_mfu < self.min_goodput_mfu

        token_costs = compute_cached_token_savings(workload)
        rec = _recommend_right_sizing(
            workload,
            is_idle=is_idle,
            is_fragmented=is_fragmented,
            vram_occupancy=vram_occupancy,
            hourly_spend=hourly_spend,
        )

        return WorkloadAuditFinding(
            workload_id=workload.workload_id,
            namespace=workload.namespace,
            gpu_type=workload.gpu_type,
            gpu_count=workload.gpu_count,
            hourly_spend_usd=hourly_spend,
            raw_mfu=round(raw_mfu, 4),
            goodput_mfu=round(goodput_mfu, 4),
            gpu_util_pct=round(workload.gpu_util_pct, 2),
            vram_occupancy_ratio=round(vram_occupancy, 4),
            idle_gpu_detected=is_idle,
            fragmented_vram_detected=is_fragmented,
            low_goodput_detected=low_goodput,
            token_costs=token_costs,
            recommendation=rec,
        )

    def audit_cluster(self, workloads: list[WorkloadTelemetry]) -> ClusterAuditReport:
        if not workloads:
            raise ValueError("workloads must contain at least one WorkloadTelemetry entry")

        findings = [self.audit_workload(w) for w in workloads]
        idle_or_frag = sum(
            1 for f in findings if f.idle_gpu_detected or f.fragmented_vram_detected
        )
        low_goodput = sum(1 for f in findings if f.low_goodput_detected)
        total_spend = sum(f.hourly_spend_usd for f in findings)
        total_savings = sum(f.recommendation.estimated_hourly_savings_usd for f in findings)
        baseline_tok_cost = sum(f.token_costs.uncached_baseline_cost_usd for f in findings)
        actual_tok_cost = sum(f.token_costs.actual_cost_usd for f in findings)
        cache_savings = sum(f.token_costs.cache_savings_usd for f in findings)

        return ClusterAuditReport(
            total_workloads=len(findings),
            idle_or_fragmented_workloads=idle_or_frag,
            low_goodput_workloads=low_goodput,
            total_hourly_gpu_spend_usd=round(total_spend, 4),
            estimated_hourly_savings_usd=round(total_savings, 4),
            total_uncached_baseline_token_cost_usd=round(baseline_tok_cost, 6),
            total_actual_token_cost_usd=round(actual_tok_cost, 6),
            total_cache_savings_usd=round(cache_savings, 6),
            findings=findings,
        )


def _demo_workloads() -> list[WorkloadTelemetry]:
    return [
        WorkloadTelemetry(
            workload_id="vllm-prod-llama70b-fp8",
            namespace="serving",
            gpu_type="H100-80GB",
            gpu_count=2,
            hourly_cost_per_gpu_usd=6.88,
            gpu_util_pct=78.5,
            vram_used_gb=132.0,
            vram_total_gb=160.0,
            achieved_tflops=920.0,
            peak_tflops=1979.0,
            productive_time_ratio=0.98,
            input_tokens=20_000_000,
            cache_read_input_tokens=15_000_000,
            output_tokens=2_500_000,
            workload_kind="serving",
        ),
        WorkloadTelemetry(
            workload_id="agent-sandbox-embed-idle",
            namespace="serving",
            gpu_type="H100-80GB",
            gpu_count=1,
            hourly_cost_per_gpu_usd=6.88,
            gpu_util_pct=8.2,
            vram_used_gb=7.5,
            vram_total_gb=80.0,
            achieved_tflops=65.0,
            peak_tflops=989.5,
            productive_time_ratio=0.95,
            input_tokens=1_200_000,
            cache_read_input_tokens=600_000,
            output_tokens=150_000,
            workload_kind="serving",
        ),
        WorkloadTelemetry(
            workload_id="reranker-staging-a10g",
            namespace="staging",
            gpu_type="A10G-24GB",
            gpu_count=1,
            hourly_cost_per_gpu_usd=1.21,
            gpu_util_pct=11.0,
            vram_used_gb=4.2,
            vram_total_gb=24.0,
            achieved_tflops=12.0,
            peak_tflops=125.0,
            productive_time_ratio=0.90,
            workload_kind="serving",
        ),
        WorkloadTelemetry(
            workload_id="fsdp-spot-pretrain-churn",
            namespace="workloads-training",
            gpu_type="A100-80GB",
            gpu_count=8,
            hourly_cost_per_gpu_usd=2.75,
            gpu_util_pct=82.0,
            vram_used_gb=560.0,
            vram_total_gb=640.0,
            achieved_tflops=1180.0,
            peak_tflops=2496.0,
            productive_time_ratio=0.62,  # high Spot restart / checkpoint overhead -> low goodput MFU
            workload_kind="training",
        ),
    ]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FinOps Goodput/MFU, Cache-Read & Idle-GPU Auditor")
    parser.add_argument("--demo", action="store_true", help="Run cluster audit on sample workloads")
    parser.add_argument("--input", type=Path, default=None, help="JSON file of WorkloadTelemetry objects")
    parser.add_argument("--idle-util-threshold", type=float, default=15.0)
    parser.add_argument("--min-goodput-mfu", type=float, default=0.35)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.input is not None:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        workloads = [WorkloadTelemetry(**item) for item in raw]
    else:
        workloads = _demo_workloads()

    auditor = GoodputIdleAuditor(
        idle_util_threshold_pct=args.idle_util_threshold,
        min_goodput_mfu=args.min_goodput_mfu,
    )
    report = auditor.audit_cluster(workloads)
    print(json.dumps(report.to_dict(), indent=2))
