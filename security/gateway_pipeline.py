#!/usr/bin/env python3
"""End-to-End AI Gateway Pipeline: Rate Limiting, Guardrails, Failover, OTel & FinOps."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_repo_module(module_name: str, rel_path: str) -> ModuleType:
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    target = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_rate_mod = _load_repo_module("gateway_token_rate_limiter", "security/token_rate_limiter.py")
_guard_mod = _load_repo_module("gateway_ai_guardrails", "security/ai-guardrails-middleware.py")
_router_mod = _load_repo_module("gateway_health_probe_router", "failover/health_probe_router.py")
_otel_mod = _load_repo_module("gateway_langfuse_instrumentation", "observability/langfuse-instrumentation.py")
_finops_mod = _load_repo_module("gateway_cost_per_token_calculator", "finops/cost-per-token-calculator.py")

TenantTokenRateLimiter = _rate_mod.TenantTokenRateLimiter
RateLimitDecision = _rate_mod.RateLimitDecision
GuardrailDecision = _guard_mod.GuardrailDecision
inspect_and_sanitize = _guard_mod.inspect_and_sanitize
MultiRegionRouter = _router_mod.MultiRegionRouter
RegionEndpoint = _router_mod.RegionEndpoint
LLMTraceSpan = _otel_mod.LLMTraceSpan
build_llm_span = _otel_mod.build_llm_span
to_otlp_attributes = _otel_mod.to_otlp_attributes
FinOpsCalculator = _finops_mod.FinOpsCalculator
INSTANCE_CATALOG = _finops_mod.INSTANCE_CATALOG
NEXT_GEN_CATALOG = _finops_mod.NEXT_GEN_CATALOG
QUANT_MULTIPLIERS = _finops_mod.QUANT_MULTIPLIERS


@dataclass(frozen=True)
class UpstreamResponse:
    """Result returned by a regional LLM serving backend."""

    success: bool
    output_text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    latency_ms: float
    cache_hit: bool = False
    error: str | None = None


BackendCallable = Callable[[RegionEndpoint, str, str, int], UpstreamResponse]


@dataclass(frozen=True)
class GatewayResult:
    """Full end-to-end outcome across admission, guardrails, routing, OTel, and FinOps."""

    allowed: bool
    status: str
    tenant_id: str
    tier: str
    model: str
    estimated_tokens: int
    actual_tokens: int
    reconciled_remaining_tokens: float
    rate_limit: RateLimitDecision
    guardrail: GuardrailDecision | None = None
    region: str | None = None
    output_text: str | None = None
    span: LLMTraceSpan | None = None
    otel_attributes: dict[str, object] | None = None
    unit_economics: dict[str, object] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def default_simulated_backend(
    endpoint: RegionEndpoint,
    sanitized_prompt: str,
    model: str,
    max_completion_tokens: int,
) -> UpstreamResponse:
    """Deterministic regional vLLM backend simulator for local pipeline testing."""
    prompt_tokens = max(1, len(sanitized_prompt.split()) * 2)
    completion_tokens = min(max_completion_tokens, max(8, prompt_tokens // 2 + 12))
    ttft_ms = round(max(12.0, endpoint.p95_latency_ms * 0.35), 2)
    tpot_ms = 8.5
    latency_ms = round(ttft_ms + (completion_tokens * tpot_ms), 2)
    return UpstreamResponse(
        success=True,
        output_text=f"[{endpoint.name}:{model}] Processed {prompt_tokens} sanitized prompt tokens.",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        latency_ms=latency_ms,
        cache_hit=False,
    )


class ProductionGatewaySimulator:
    """Wires admission rate limiting, guardrails, failover routing, OTel GenAI, and FinOps."""

    def __init__(
        self,
        rate_limiter: TenantTokenRateLimiter | None = None,
        router: MultiRegionRouter | None = None,
        finops_calculator: FinOpsCalculator | None = None,
        *,
        instance_preset: str = "p5.48xlarge-on-demand",
        quant: str = "fp8",
        duty_cycle: float = 0.70,
        max_chars: int = 32768,
        capture_content: bool = False,
        provider: str = "vllm",
        backend: BackendCallable | None = None,
    ) -> None:
        self.rate_limiter = rate_limiter or TenantTokenRateLimiter()
        self.router = router or MultiRegionRouter(
            regions=[
                RegionEndpoint(name="us-east-1", priority=0, p95_latency_ms=110.0),
                RegionEndpoint(name="us-west-2", priority=1, p95_latency_ms=145.0),
            ],
            failure_threshold=2,
            ejection_sec=30.0,
        )
        self.finops_calculator = finops_calculator or FinOpsCalculator()
        self.instance_preset = instance_preset
        self.quant = quant
        self.duty_cycle = duty_cycle
        self.max_chars = max_chars
        self.capture_content = capture_content
        self.provider = provider
        self.backend = backend or default_simulated_backend

    @staticmethod
    def estimate_tokens(prompt: str, max_completion_tokens: int = 128) -> int:
        prompt_est = max(1, len(prompt.split()) * 2)
        return prompt_est + max(1, max_completion_tokens)

    def unit_economics(self):
        """Return the FinOps InstanceProfile and TokenEconomicsReport for the active preset."""
        all_profiles = {**self.finops_calculator.catalog, **NEXT_GEN_CATALOG}
        profile = all_profiles.get(self.instance_preset)
        if profile is None:
            raise KeyError(f"Unknown instance preset: {self.instance_preset}")
        if self.quant not in self.finops_calculator.quant_multipliers:
            raise ValueError(f"Unsupported quantization: {self.quant!r}")
        mult = self.finops_calculator.quant_multipliers[self.quant]
        effective_mult = mult if (self.quant != "nvfp4" or profile.native_nvfp4) else min(mult, 1.9)
        report = self.finops_calculator.evaluate(
            hourly_rate=profile.hourly_usd,
            tokens_per_second=profile.tps_fp16 * effective_mult,
            duty_cycle_utilization=self.duty_cycle,
        )
        return profile, report

    def process_request(
        self,
        prompt: str,
        tenant_id: str,
        *,
        tier: str = "free",
        model: str = "llama-3.3-70b",
        estimated_tokens: int | None = None,
        max_completion_tokens: int = 128,
        now: float | None = None,
        capture_content: bool | None = None,
        backend: BackendCallable | None = None,
    ) -> GatewayResult:
        """Execute the full gateway pipeline and return structured telemetry + economics."""
        ts = now if now is not None else time.time()
        est_tokens = (
            estimated_tokens
            if estimated_tokens is not None
            else self.estimate_tokens(prompt, max_completion_tokens)
        )

        # 1. Admission & TPM/RPM token-bucket check
        rate_decision = self.rate_limiter.check_and_consume(
            tenant_id=tenant_id,
            tier=tier,
            estimated_tokens=est_tokens,
            now=ts,
        )
        if not rate_decision.allowed:
            return GatewayResult(
                allowed=False,
                status="rate_limited",
                tenant_id=tenant_id,
                tier=tier,
                model=model,
                estimated_tokens=est_tokens,
                actual_tokens=0,
                reconciled_remaining_tokens=rate_decision.remaining_tokens,
                rate_limit=rate_decision,
                error=rate_decision.reason,
            )

        # 2. Security guardrails (Unicode Tag normalization, injection block, PII/PEM redaction)
        # Refund reserved tokens on block and do not touch router health.
        guard_decision = inspect_and_sanitize(prompt, max_chars=self.max_chars)
        if not guard_decision.allowed:
            reconciled = self.rate_limiter.reconcile_tokens(
                tenant_id=tenant_id,
                tier=tier,
                estimated_tokens=est_tokens,
                actual_tokens=0,
                now=ts,
            )
            return GatewayResult(
                allowed=False,
                status="blocked_guardrail",
                tenant_id=tenant_id,
                tier=tier,
                model=model,
                estimated_tokens=est_tokens,
                actual_tokens=0,
                reconciled_remaining_tokens=reconciled,
                rate_limit=rate_decision,
                guardrail=guard_decision,
                error="; ".join(guard_decision.blocked_reasons),
            )

        # 3. Multi-region routing + active circuit breaker
        endpoint = self.router.select_region(now=ts)
        active_backend = backend or self.backend
        upstream = active_backend(endpoint, guard_decision.sanitized_text, model, max_completion_tokens)
        self.router.record_outcome(
            endpoint.name,
            success=upstream.success,
            latency_ms=upstream.latency_ms,
            now=ts,
        )
        if not upstream.success:
            reconciled = self.rate_limiter.reconcile_tokens(
                tenant_id=tenant_id,
                tier=tier,
                estimated_tokens=est_tokens,
                actual_tokens=0,
                now=ts,
            )
            return GatewayResult(
                allowed=False,
                status="upstream_error",
                tenant_id=tenant_id,
                tier=tier,
                model=model,
                estimated_tokens=est_tokens,
                actual_tokens=0,
                reconciled_remaining_tokens=reconciled,
                rate_limit=rate_decision,
                guardrail=guard_decision,
                region=endpoint.name,
                error=upstream.error or "upstream_inference_failed",
            )

        # 4. FinOps unit-cost attribution + OTel GenAI span (capture_content=False privacy guard)
        _, econ = self.unit_economics()
        span = build_llm_span(
            model=model,
            tenant_id=tenant_id,
            prompt_tokens=upstream.prompt_tokens,
            completion_tokens=upstream.completion_tokens,
            ttft_ms=upstream.ttft_ms,
            tpot_ms=upstream.tpot_ms,
            cache_hit=upstream.cache_hit,
            prompt_cost_per_1m=econ.prompt_cost_per_1m_tokens,
            completion_cost_per_1m=econ.completion_cost_per_1m_tokens,
            provider=self.provider,
        )
        effective_capture = self.capture_content if capture_content is None else capture_content
        otel_attrs = to_otlp_attributes(
            span,
            capture_content=effective_capture,
            input_messages=guard_decision.sanitized_text,
            output_messages=upstream.output_text,
        )
        otel_attrs["cloud.region"] = endpoint.name
        otel_attrs["finops.instance_preset"] = self.instance_preset
        otel_attrs["finops.quant"] = self.quant

        # 5. Token reconciliation
        actual_tokens = upstream.prompt_tokens + upstream.completion_tokens
        reconciled = self.rate_limiter.reconcile_tokens(
            tenant_id=tenant_id,
            tier=tier,
            estimated_tokens=est_tokens,
            actual_tokens=actual_tokens,
            now=ts,
        )

        return GatewayResult(
            allowed=True,
            status="ok",
            tenant_id=tenant_id,
            tier=tier,
            model=model,
            estimated_tokens=est_tokens,
            actual_tokens=actual_tokens,
            reconciled_remaining_tokens=reconciled,
            rate_limit=rate_decision,
            guardrail=guard_decision,
            region=endpoint.name,
            output_text=upstream.output_text,
            span=span,
            otel_attributes=otel_attrs,
            unit_economics={
                "instance_preset": self.instance_preset,
                "quant": self.quant,
                "duty_cycle": self.duty_cycle,
                "prompt_cost_per_1m_tokens": econ.prompt_cost_per_1m_tokens,
                "completion_cost_per_1m_tokens": econ.completion_cost_per_1m_tokens,
                "blended_cost_per_1m_tokens": econ.blended_cost_per_1m_tokens,
                "request_cost_usd": span.estimated_cost_usd,
            },
        )


def build_arg_parser() -> argparse.ArgumentParser:
    presets = [*INSTANCE_CATALOG.keys(), *NEXT_GEN_CATALOG.keys()]
    parser = argparse.ArgumentParser(
        description="Production AI Gateway End-to-End Pipeline Simulator"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Summarize inference latency for ops@example.com.",
        help="User prompt to evaluate through rate limit, guardrails, routing, OTel, and FinOps.",
    )
    parser.add_argument("--tenant", type=str, default="tenant-demo", help="Tenant identifier.")
    parser.add_argument(
        "--tier",
        choices=["free", "pro", "enterprise"],
        default="pro",
        help="Tenant rate-limit quota tier.",
    )
    parser.add_argument("--model", type=str, default="llama-3.3-70b", help="Target LLM model.")
    parser.add_argument(
        "--preset",
        choices=presets,
        default="p5.48xlarge-on-demand",
        help="GPU instance profile for FinOps unit-cost attribution.",
    )
    parser.add_argument(
        "--quant",
        choices=list(QUANT_MULTIPLIERS),
        default="fp8",
        help="Inference quantization mode for FinOps throughput scaling.",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=128,
        help="Estimated/maximum completion tokens for admission budget.",
    )
    parser.add_argument(
        "--capture-content",
        action="store_true",
        help="Opt in to capturing gen_ai.input.messages / gen_ai.output.messages in OTel attributes.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    sim = ProductionGatewaySimulator(
        instance_preset=args.preset,
        quant=args.quant,
        capture_content=args.capture_content,
    )
    result = sim.process_request(
        prompt=args.prompt,
        tenant_id=args.tenant,
        tier=args.tier,
        model=args.model,
        max_completion_tokens=args.max_completion_tokens,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
