#!/usr/bin/env python3
"""OpenTelemetry GenAI Inference Span & CI Evaluation Gate (`gen_ai.evaluation.result`).

Emits spec-aligned `gen_ai.client.inference` spans (TTFC, TPOC, input/output and
`cache_read.input_tokens`) alongside `gen_ai.evaluation.result` events to gate
quantized or speculative-decoding rollouts against BF16 baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class InferenceSample:
    sample_id: str
    model: str
    quantization: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    time_to_first_chunk_sec: float
    time_per_output_chunk_sec: float
    faithfulness_score: float
    quality_score: float
    cost_usd: float | None = None
    provider: str = "vllm"
    operation: str = "chat"


@dataclass(frozen=True)
class TokenPricingProfile:
    uncached_input_per_1m_usd: float = 0.20
    cached_input_per_1m_usd: float = 0.02
    output_per_1m_usd: float = 0.80


@dataclass(frozen=True)
class EvaluationThresholds:
    min_faithfulness: float = 0.85
    max_faithfulness_drop: float = 0.03
    min_quality: float = 0.80
    max_quality_drop: float = 0.04
    max_ttft_regression_ratio: float = 1.15
    max_tpot_regression_ratio: float = 1.15
    max_cost_regression_ratio: float = 1.05


@dataclass(frozen=True)
class GenAIClientInferenceSpan:
    name: str
    trace_id: str
    span_id: str
    response_id: str
    attributes: dict[str, Any]


@dataclass(frozen=True)
class GenAIEvaluationResultEvent:
    event_name: str
    trace_id: str
    span_id: str
    attributes: dict[str, Any]


@dataclass(frozen=True)
class CohortMetrics:
    model: str
    quantization: str
    sample_count: int
    mean_faithfulness: float
    mean_quality: float
    mean_ttft_sec: float
    mean_tpot_sec: float
    total_input_tokens: int
    total_cache_read_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    cost_per_1m_tokens_usd: float


@dataclass(frozen=True)
class EvaluationGateReport:
    passed: bool
    failed_checks: list[str]
    baseline: CohortMetrics
    candidate: CohortMetrics
    spans: list[GenAIClientInferenceSpan] = field(default_factory=list)
    evaluation_events: list[GenAIEvaluationResultEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failed_checks": list(self.failed_checks),
            "baseline": asdict(self.baseline),
            "candidate": asdict(self.candidate),
            "spans": [asdict(s) for s in self.spans],
            "evaluation_events": [asdict(e) for e in self.evaluation_events],
        }


def compute_sample_cost_usd(
    sample: InferenceSample,
    pricing: TokenPricingProfile | None = None,
) -> float:
    if sample.cost_usd is not None:
        return round(sample.cost_usd, 8)
    prof = pricing or TokenPricingProfile()
    cached = min(max(0, sample.cache_read_input_tokens), max(0, sample.input_tokens))
    uncached = max(0, sample.input_tokens - cached)
    total = (
        (uncached * prof.uncached_input_per_1m_usd)
        + (cached * prof.cached_input_per_1m_usd)
        + (max(0, sample.output_tokens) * prof.output_per_1m_usd)
    ) / 1_000_000.0
    return round(total, 8)


def build_client_inference_span(
    sample: InferenceSample,
    *,
    trace_id: str | None = None,
    pricing: TokenPricingProfile | None = None,
) -> GenAIClientInferenceSpan:
    """Emit an OTel `gen_ai.client.inference` span with latency and cache-read attributes."""
    if sample.input_tokens < 0 or sample.output_tokens < 0 or sample.cache_read_input_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if sample.cache_read_input_tokens > sample.input_tokens:
        raise ValueError("cache_read_input_tokens cannot exceed input_tokens")

    tid = trace_id or uuid.uuid4().hex
    sid = uuid.uuid4().hex[:16]
    response_id = f"resp_{uuid.uuid4().hex[:12]}"
    cost_usd = compute_sample_cost_usd(sample, pricing)

    attrs: dict[str, Any] = {
        "gen_ai.operation.name": sample.operation,
        "gen_ai.provider.name": sample.provider,
        "gen_ai.request.model": sample.model,
        "gen_ai.response.model": sample.model,
        "gen_ai.response.id": response_id,
        "gen_ai.client.inference.time_to_first_chunk": round(sample.time_to_first_chunk_sec, 6),
        "gen_ai.client.inference.time_per_output_chunk": round(sample.time_per_output_chunk_sec, 6),
        "gen_ai.usage.input_tokens": sample.input_tokens,
        "gen_ai.usage.output_tokens": sample.output_tokens,
        "gen_ai.usage.cache_read.input_tokens": sample.cache_read_input_tokens,
        "gen_ai.quantization": sample.quantization,
        "gen_ai.estimated_cost_usd": cost_usd,
    }
    return GenAIClientInferenceSpan(
        name="gen_ai.client.inference",
        trace_id=tid,
        span_id=sid,
        response_id=response_id,
        attributes=attrs,
    )


def build_evaluation_result_event(
    *,
    evaluation_name: str,
    score_value: float,
    passed: bool,
    explanation: str,
    trace_id: str,
    span_id: str,
    response_id: str,
) -> GenAIEvaluationResultEvent:
    """Build an OpenTelemetry `gen_ai.evaluation.result` semantic convention event."""
    return GenAIEvaluationResultEvent(
        event_name="gen_ai.evaluation.result",
        trace_id=trace_id,
        span_id=span_id,
        attributes={
            "gen_ai.evaluation.name": evaluation_name,
            "gen_ai.evaluation.score.value": round(score_value, 6),
            "gen_ai.evaluation.score.label": "pass" if passed else "fail",
            "gen_ai.evaluation.explanation": explanation,
            "gen_ai.response.id": response_id,
        },
    )


def _summarize_cohort(
    samples: list[InferenceSample],
    pricing: TokenPricingProfile,
) -> CohortMetrics:
    if not samples:
        raise ValueError("Sample cohort must contain at least one InferenceSample")
    count = len(samples)
    total_in = sum(s.input_tokens for s in samples)
    total_cached = sum(s.cache_read_input_tokens for s in samples)
    total_out = sum(s.output_tokens for s in samples)
    total_tokens = total_in + total_out
    total_cost = sum(compute_sample_cost_usd(s, pricing) for s in samples)
    cost_per_1m = (total_cost / total_tokens) * 1_000_000.0 if total_tokens > 0 else 0.0

    return CohortMetrics(
        model=samples[0].model,
        quantization=samples[0].quantization,
        sample_count=count,
        mean_faithfulness=round(sum(s.faithfulness_score for s in samples) / count, 4),
        mean_quality=round(sum(s.quality_score for s in samples) / count, 4),
        mean_ttft_sec=round(sum(s.time_to_first_chunk_sec for s in samples) / count, 6),
        mean_tpot_sec=round(sum(s.time_per_output_chunk_sec for s in samples) / count, 6),
        total_input_tokens=total_in,
        total_cache_read_input_tokens=total_cached,
        total_output_tokens=total_out,
        total_cost_usd=round(total_cost, 6),
        cost_per_1m_tokens_usd=round(cost_per_1m, 4),
    )


class GenAIEvaluationGate:
    """CI evaluation gate comparing candidate quantized/speculative rollouts to BF16 baselines."""

    def __init__(
        self,
        thresholds: EvaluationThresholds | None = None,
        pricing: TokenPricingProfile | None = None,
    ) -> None:
        self.thresholds = thresholds or EvaluationThresholds()
        self.pricing = pricing or TokenPricingProfile()

    def evaluate_rollout(
        self,
        baseline_samples: list[InferenceSample],
        candidate_samples: list[InferenceSample],
    ) -> EvaluationGateReport:
        baseline = _summarize_cohort(baseline_samples, self.pricing)
        candidate = _summarize_cohort(candidate_samples, self.pricing)

        spans: list[GenAIClientInferenceSpan] = []
        for sample in [*baseline_samples, *candidate_samples]:
            spans.append(build_client_inference_span(sample, pricing=self.pricing))

        anchor_span = spans[-1]
        th = self.thresholds

        faithfulness_ok = (
            candidate.mean_faithfulness >= th.min_faithfulness
            and candidate.mean_faithfulness >= (baseline.mean_faithfulness - th.max_faithfulness_drop)
        )
        quality_ok = (
            candidate.mean_quality >= th.min_quality
            and candidate.mean_quality >= (baseline.mean_quality - th.max_quality_drop)
        )
        ttft_ratio = (
            candidate.mean_ttft_sec / baseline.mean_ttft_sec if baseline.mean_ttft_sec > 0 else 1.0
        )
        tpot_ratio = (
            candidate.mean_tpot_sec / baseline.mean_tpot_sec if baseline.mean_tpot_sec > 0 else 1.0
        )
        latency_ok = (
            ttft_ratio <= th.max_ttft_regression_ratio and tpot_ratio <= th.max_tpot_regression_ratio
        )
        cost_ratio = (
            candidate.cost_per_1m_tokens_usd / baseline.cost_per_1m_tokens_usd
            if baseline.cost_per_1m_tokens_usd > 0
            else 1.0
        )
        cost_ok = cost_ratio <= th.max_cost_regression_ratio

        checks: list[tuple[str, float, bool, str]] = [
            (
                "faithfulness",
                candidate.mean_faithfulness,
                faithfulness_ok,
                (
                    f"candidate={candidate.mean_faithfulness:.4f} vs baseline={baseline.mean_faithfulness:.4f} "
                    f"(min={th.min_faithfulness:.2f}, max_drop={th.max_faithfulness_drop:.2f})"
                ),
            ),
            (
                "quality",
                candidate.mean_quality,
                quality_ok,
                (
                    f"candidate={candidate.mean_quality:.4f} vs baseline={baseline.mean_quality:.4f} "
                    f"(min={th.min_quality:.2f}, max_drop={th.max_quality_drop:.2f})"
                ),
            ),
            (
                "latency",
                max(ttft_ratio, tpot_ratio),
                latency_ok,
                (
                    f"ttft_ratio={ttft_ratio:.3f} (<= {th.max_ttft_regression_ratio:.2f}), "
                    f"tpot_ratio={tpot_ratio:.3f} (<= {th.max_tpot_regression_ratio:.2f})"
                ),
            ),
            (
                "cost",
                cost_ratio,
                cost_ok,
                (
                    f"cost_ratio={cost_ratio:.3f} (candidate=${candidate.cost_per_1m_tokens_usd:.4f}/1M vs "
                    f"baseline=${baseline.cost_per_1m_tokens_usd:.4f}/1M)"
                ),
            ),
        ]

        failed_checks: list[str] = []
        events: list[GenAIEvaluationResultEvent] = []
        for name, score, ok, explanation in checks:
            if not ok:
                failed_checks.append(name)
            events.append(
                build_evaluation_result_event(
                    evaluation_name=name,
                    score_value=score,
                    passed=ok,
                    explanation=explanation,
                    trace_id=anchor_span.trace_id,
                    span_id=anchor_span.span_id,
                    response_id=anchor_span.response_id,
                )
            )

        return EvaluationGateReport(
            passed=len(failed_checks) == 0,
            failed_checks=failed_checks,
            baseline=baseline,
            candidate=candidate,
            spans=spans,
            evaluation_events=events,
        )


def run_ci_gate_demo(*, simulate_regression: bool = False) -> EvaluationGateReport:
    baseline = [
        InferenceSample(
            sample_id="b1",
            model="llama-3.3-70b-bf16",
            quantization="bf16",
            input_tokens=4000,
            output_tokens=400,
            cache_read_input_tokens=3000,
            time_to_first_chunk_sec=0.095,
            time_per_output_chunk_sec=0.022,
            faithfulness_score=0.94,
            quality_score=0.92,
            cost_usd=0.0011,
        ),
        InferenceSample(
            sample_id="b2",
            model="llama-3.3-70b-bf16",
            quantization="bf16",
            input_tokens=4000,
            output_tokens=420,
            cache_read_input_tokens=3200,
            time_to_first_chunk_sec=0.102,
            time_per_output_chunk_sec=0.023,
            faithfulness_score=0.93,
            quality_score=0.91,
            cost_usd=0.00115,
        ),
    ]

    candidate = [
        InferenceSample(
            sample_id="c1",
            model="llama-3.3-70b-fp8-spec",
            quantization="fp8-speculative",
            input_tokens=4000,
            output_tokens=400,
            cache_read_input_tokens=3000,
            time_to_first_chunk_sec=0.068 if not simulate_regression else 0.165,
            time_per_output_chunk_sec=0.012 if not simulate_regression else 0.036,
            faithfulness_score=0.92 if not simulate_regression else 0.78,
            quality_score=0.90 if not simulate_regression else 0.76,
            cost_usd=0.00062 if not simulate_regression else 0.0015,
        ),
        InferenceSample(
            sample_id="c2",
            model="llama-3.3-70b-fp8-spec",
            quantization="fp8-speculative",
            input_tokens=4000,
            output_tokens=420,
            cache_read_input_tokens=3200,
            time_to_first_chunk_sec=0.071 if not simulate_regression else 0.170,
            time_per_output_chunk_sec=0.013 if not simulate_regression else 0.038,
            faithfulness_score=0.92 if not simulate_regression else 0.79,
            quality_score=0.90 if not simulate_regression else 0.75,
            cost_usd=0.00065 if not simulate_regression else 0.0016,
        ),
    ]
    return GenAIEvaluationGate().evaluate_rollout(baseline, candidate)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OTel GenAI CI Rollout Evaluation Gate")
    parser.add_argument("--demo", action="store_true", help="Run BF16 vs FP8+speculative CI gate demo")
    parser.add_argument(
        "--simulate-regression",
        action="store_true",
        help="Simulate degraded candidate metrics to test CI gate rejection",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    report = run_ci_gate_demo(simulate_regression=args.simulate_regression)
    print(json.dumps(report.to_dict(), indent=2))
    sys.exit(0 if report.passed else 1)
