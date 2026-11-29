"""Token-aware dual-bucket rate limiter (RPM + TPM) for multi-tenant LLM gateways."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TenantQuota:
    rpm: int
    tpm: int
    burst_multiplier: float = 1.5


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    remaining_requests: float
    remaining_tokens: float
    retry_after_sec: float = 0.0
    reason: str = "ok"


@dataclass
class _BucketState:
    req_tokens: float
    tok_tokens: float
    last_refill: float


DEFAULT_TIER_QUOTAS: dict[str, TenantQuota] = {
    "free": TenantQuota(rpm=30, tpm=20_000, burst_multiplier=1.0),
    "pro": TenantQuota(rpm=300, tpm=250_000, burst_multiplier=1.5),
    "enterprise": TenantQuota(rpm=3000, tpm=2_500_000, burst_multiplier=2.0),
}


class TenantTokenRateLimiter:
    """Enforces per-tenant request and estimated token limits via token buckets."""

    def __init__(self, quotas: dict[str, TenantQuota] | None = None) -> None:
        self.quotas = quotas or dict(DEFAULT_TIER_QUOTAS)
        self._state: dict[str, _BucketState] = {}

    def _get_or_init(self, tenant_id: str, quota: TenantQuota, now: float) -> _BucketState:
        st = self._state.get(tenant_id)
        if st is None:
            st = _BucketState(
                req_tokens=float(quota.rpm) * quota.burst_multiplier,
                tok_tokens=float(quota.tpm) * quota.burst_multiplier,
                last_refill=now,
            )
            self._state[tenant_id] = st
            return st

        elapsed = max(0.0, now - st.last_refill)
        st.req_tokens = min(
            float(quota.rpm) * quota.burst_multiplier,
            st.req_tokens + elapsed * (quota.rpm / 60.0),
        )
        st.tok_tokens = min(
            float(quota.tpm) * quota.burst_multiplier,
            st.tok_tokens + elapsed * (quota.tpm / 60.0),
        )
        st.last_refill = now
        return st

    def check_and_consume(
        self,
        tenant_id: str,
        tier: str,
        estimated_tokens: int,
        now: float,
    ) -> RateLimitDecision:
        if estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be positive")
        quota = self.quotas.get(tier, self.quotas["free"])
        st = self._get_or_init(tenant_id, quota, now)

        if st.req_tokens < 1.0:
            wait = (1.0 - st.req_tokens) / (quota.rpm / 60.0)
            return RateLimitDecision(False, st.req_tokens, st.tok_tokens, round(wait, 2), "rpm_exhausted")

        if st.tok_tokens < float(estimated_tokens):
            wait = (float(estimated_tokens) - st.tok_tokens) / (quota.tpm / 60.0)
            return RateLimitDecision(False, st.req_tokens, st.tok_tokens, round(wait, 2), "tpm_exhausted")

        st.req_tokens -= 1.0
        st.tok_tokens -= float(estimated_tokens)
        return RateLimitDecision(True, round(st.req_tokens, 2), round(st.tok_tokens, 2), 0.0, "ok")

    def reconcile_tokens(
        self,
        tenant_id: str,
        tier: str,
        estimated_tokens: int,
        actual_tokens: int,
        now: float,
    ) -> float:
        """Adjust token bucket after streaming finishes by refunding unused estimate or debiting overage."""
        if estimated_tokens <= 0 or actual_tokens < 0:
            raise ValueError("estimated_tokens must be positive and actual_tokens non-negative")
        quota = self.quotas.get(tier, self.quotas["free"])
        st = self._get_or_init(tenant_id, quota, now)
        delta = float(estimated_tokens - actual_tokens)
        max_cap = float(quota.tpm) * quota.burst_multiplier
        st.tok_tokens = max(0.0, min(max_cap, st.tok_tokens + delta))
        return round(st.tok_tokens, 2)
