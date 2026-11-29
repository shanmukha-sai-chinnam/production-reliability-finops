#!/usr/bin/env python3
"""Multi-Region Health Probe & EWMA Circuit-Breaker Failover Router."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol


@dataclass
class RegionEndpoint:
    name: str
    priority: int
    p95_latency_ms: float = 120.0
    consecutive_failures: int = 0
    ejected_until: float = 0.0
    times_ejected: int = 0
    active_healthy: bool = True

    def is_healthy(self, now: float, max_p95_ms: float = 1500.0) -> bool:
        if not self.active_healthy:
            return False
        if now < self.ejected_until:
            return False
        return self.p95_latency_ms <= max_p95_ms


class RoutingPolicy(Protocol):
    def select(self, regions: list[RegionEndpoint], now: float) -> RegionEndpoint: ...
    def on_outcome(
        self, endpoint: RegionEndpoint, success: bool, latency_ms: float, now: float
    ) -> None: ...


class CircuitBreakerPolicy:
    """EWMA-smoothed latency and exponential-backoff consecutive-error ejection policy."""

    def __init__(
        self,
        failure_threshold: int = 3,
        ejection_sec: float = 30.0,
        max_ejection_sec: float = 120.0,
        max_p95_ms: float = 1500.0,
        ewma_alpha: float = 0.5,
    ) -> None:
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0.0, 1.0]")
        if max_ejection_sec < ejection_sec:
            raise ValueError("max_ejection_sec must be >= ejection_sec")
        self.failure_threshold = failure_threshold
        self.ejection_sec = ejection_sec
        self.max_ejection_sec = max_ejection_sec
        self.max_p95_ms = max_p95_ms
        self.ewma_alpha = ewma_alpha

    def select(self, regions: list[RegionEndpoint], now: float) -> RegionEndpoint:
        for region in regions:
            if region.is_healthy(now, self.max_p95_ms):
                return region
        return regions[0]

    def on_outcome(
        self, endpoint: RegionEndpoint, success: bool, latency_ms: float, now: float
    ) -> None:
        if success and endpoint.ejected_until > 0 and now >= endpoint.ejected_until:
            endpoint.ejected_until = 0.0
            endpoint.p95_latency_ms = latency_ms
        else:
            endpoint.p95_latency_ms = round(
                (self.ewma_alpha * latency_ms)
                + ((1.0 - self.ewma_alpha) * endpoint.p95_latency_ms),
                2,
            )

        if success:
            endpoint.consecutive_failures = 0
            if endpoint.p95_latency_ms <= self.max_p95_ms and endpoint.times_ejected > 0:
                endpoint.times_ejected -= 1
            return

        endpoint.consecutive_failures += 1
        if endpoint.consecutive_failures >= self.failure_threshold:
            endpoint.times_ejected += 1
            backoff = min(self.max_ejection_sec, self.ejection_sec * endpoint.times_ejected)
            endpoint.ejected_until = now + backoff
            endpoint.consecutive_failures = 0


class MultiRegionRouter:
    def __init__(
        self,
        regions: list[RegionEndpoint],
        failure_threshold: int = 3,
        ejection_sec: float = 30.0,
        max_ejection_sec: float = 120.0,
        max_p95_ms: float = 1500.0,
        ewma_alpha: float = 0.5,
        policy: RoutingPolicy | None = None,
    ) -> None:
        if not regions:
            raise ValueError("regions must not be empty")
        self.regions = sorted(regions, key=lambda r: r.priority)
        self.max_p95_ms = max_p95_ms
        self.policy: RoutingPolicy = policy or CircuitBreakerPolicy(
            failure_threshold=failure_threshold,
            ejection_sec=ejection_sec,
            max_ejection_sec=max_ejection_sec,
            max_p95_ms=max_p95_ms,
            ewma_alpha=ewma_alpha,
        )

    def select_region(self, now: float | None = None) -> RegionEndpoint:
        ts = now if now is not None else time.time()
        return self.policy.select(self.regions, ts)

    def record_outcome(
        self, region_name: str, success: bool, latency_ms: float, now: float | None = None
    ) -> None:
        ts = now if now is not None else time.time()
        target = next((r for r in self.regions if r.name == region_name), None)
        if target is None:
            raise KeyError(f"Unknown region: {region_name}")
        self.policy.on_outcome(target, success, latency_ms, ts)

    def record_probe(self, region_name: str, healthy: bool, latency_ms: float | None = None) -> None:
        target = next((r for r in self.regions if r.name == region_name), None)
        if target is None:
            raise KeyError(f"Unknown region: {region_name}")
        target.active_healthy = healthy
        if healthy and latency_ms is not None:
            target.p95_latency_ms = round(latency_ms, 2)

    def status(self, now: float | None = None) -> list[dict[str, object]]:
        ts = now if now is not None else time.time()
        return [
            {
                "name": r.name,
                "priority": r.priority,
                "healthy": r.is_healthy(ts, self.max_p95_ms),
                "active_healthy": r.active_healthy,
                "ewma_latency_ms": r.p95_latency_ms,
                "consecutive_failures": r.consecutive_failures,
                "times_ejected": r.times_ejected,
                "ejected_remaining_sec": round(max(0.0, r.ejected_until - ts), 2),
            }
            for r in self.regions
        ]
