#!/usr/bin/env python3
"""Cost-Per-Token & FinOps Economic Calculator for LLM Infrastructure.

Models 2026 cloud GPU profiles (A10G/A100/H100 + H200/B200/GB200 Blackwell) via
typed `InstanceProfile` dataclasses and computes unit economics through `FinOpsCalculator`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class InstanceProfile:
    name: str
    hourly_usd: float
    gpus: int
    hardware: str
    tps_fp16: float
    native_nvfp4: bool = False


# Baseline AWS us-east-1 GPU fleet catalog (updated post-2025 P4d/P5 price cuts).
INSTANCE_CATALOG: dict[str, InstanceProfile] = {
    "g5.2xlarge-on-demand": InstanceProfile("g5.2xlarge-on-demand", 1.21, 1, "1x A10G 24GB", 65.0),
    "g5.2xlarge-spot": InstanceProfile("g5.2xlarge-spot", 0.52, 1, "1x A10G 24GB", 65.0),
    "p4d.24xlarge-on-demand": InstanceProfile("p4d.24xlarge-on-demand", 21.96, 8, "8x A100 40GB", 1450.0),
    "p4d.24xlarge-spot": InstanceProfile("p4d.24xlarge-spot", 9.88, 8, "8x A100 40GB", 1450.0),
    "p5.48xlarge-on-demand": InstanceProfile("p5.48xlarge-on-demand", 55.04, 8, "8x H100 80GB", 3600.0),
    "p5.48xlarge-spot": InstanceProfile("p5.48xlarge-spot", 19.50, 8, "8x H100 80GB", 3600.0),
}

GPU_INSTANCE_PRESETS = {
    k: {"hourly_usd": v.hourly_usd, "gpus": v.gpus, "model": v.hardware, "tps_fp16": v.tps_fp16}
    for k, v in INSTANCE_CATALOG.items()
}

QUANT_MULTIPLIERS = {
    "fp16": 1.0,
    "fp8": 1.9,
    "awq": 1.7,
    "nvfp4": 2.8,
}

# Hopper H200 (p5e) & Blackwell B200/GB200 NVL72 (p6-b200 / p6e-gb200) capacity-block economics.
NEXT_GEN_CATALOG: dict[str, InstanceProfile] = {
    "p5e.48xlarge-h200": InstanceProfile(
        "p5e.48xlarge-h200", 54.92, 8, "8x H200 141GB HBM3e", 4800.0, native_nvfp4=False
    ),
    "p6-b200.48xlarge": InstanceProfile(
        "p6-b200.48xlarge", 113.67, 8, "8x B200 192GB HBM3e", 9200.0, native_nvfp4=True
    ),
    "p6e-gb200-nvl72-8gpu-slice": InstanceProfile(
        "p6e-gb200-nvl72-8gpu-slice", 84.64, 8, "8x GB200 NVLink5 (10.58/GPU-hr)", 10800.0, native_nvfp4=True
    ),
}


@dataclass(frozen=True)
class TokenEconomicsReport:
    hourly_instance_cost: float
    peak_tokens_per_sec: float
    effective_tokens_per_sec: float
    duty_cycle_utilization: float
    total_tokens_per_hour: int
    blended_cost_per_1m_tokens: float
    prompt_cost_per_1m_tokens: float
    completion_cost_per_1m_tokens: float


class FinOpsCalculator:
    """Computes blended/prompt/completion $/1M token economics and break-even duty cycles."""

    def __init__(
        self,
        catalog: dict[str, InstanceProfile] | None = None,
        quant_multipliers: dict[str, float] | None = None,
    ) -> None:
        self.catalog = catalog or INSTANCE_CATALOG
        self.quant_multipliers = quant_multipliers or QUANT_MULTIPLIERS

    @staticmethod
    def evaluate(
        hourly_rate: float, tokens_per_second: float, duty_cycle_utilization: float = 0.70
    ) -> TokenEconomicsReport:
        if hourly_rate < 0 or tokens_per_second <= 0 or not (0.0 < duty_cycle_utilization <= 1.0):
            raise ValueError("Invalid FinOps economic inputs.")

        effective_tps = tokens_per_second * duty_cycle_utilization
        tokens_per_hour = effective_tps * 3600.0
        cost_per_million = (hourly_rate / tokens_per_hour) * 1_000_000.0

        return TokenEconomicsReport(
            hourly_instance_cost=round(hourly_rate, 4),
            peak_tokens_per_sec=round(tokens_per_second, 2),
            effective_tokens_per_sec=round(effective_tps, 2),
            duty_cycle_utilization=duty_cycle_utilization,
            total_tokens_per_hour=int(tokens_per_hour),
            blended_cost_per_1m_tokens=round(cost_per_million, 4),
            prompt_cost_per_1m_tokens=round(cost_per_million * 0.35, 4),
            completion_cost_per_1m_tokens=round(cost_per_million * 1.65, 4),
        )

    def compare_all(
        self,
        duty_cycle: float = 0.70,
        quant: str = "fp8",
        include_next_gen: bool = False,
    ) -> list[dict[str, object]]:
        if quant not in self.quant_multipliers:
            raise ValueError(f"Unsupported quantization {quant!r}")
        mult = self.quant_multipliers[quant]
        profiles = list(self.catalog.values())
        if include_next_gen:
            profiles.extend(NEXT_GEN_CATALOG.values())

        results: list[dict[str, object]] = []
        for p in profiles:
            # Non-Blackwell GPUs emulate NVFP4 via dequantize-to-FP8/BF16 (~1.9x ceiling).
            effective_mult = mult if (quant != "nvfp4" or p.native_nvfp4) else min(mult, 1.9)
            results.append(
                {
                    "preset": p.name,
                    "hardware": p.hardware,
                    "quant": quant,
                    "native_nvfp4": p.native_nvfp4,
                    **asdict(self.evaluate(p.hourly_usd, p.tps_fp16 * effective_mult, duty_cycle)),
                }
            )
        return results

    @staticmethod
    def break_even_utilization(
        hourly_rate: float, tokens_per_second: float, target_api_cost_per_1m: float
    ) -> float | None:
        if hourly_rate < 0 or tokens_per_second <= 0 or target_api_cost_per_1m <= 0:
            raise ValueError("Invalid FinOps break-even inputs.")
        required = (hourly_rate * 1_000_000.0) / (tokens_per_second * 3600.0 * target_api_cost_per_1m)
        return round(required, 4) if required <= 1.0 else None


_DEFAULT_CALC = FinOpsCalculator()


def calculate_token_economics(
    hourly_rate: float,
    tokens_per_second: float,
    duty_cycle_utilization: float = 0.70,
) -> TokenEconomicsReport:
    return _DEFAULT_CALC.evaluate(hourly_rate, tokens_per_second, duty_cycle_utilization)


def compare_presets(
    duty_cycle: float = 0.70,
    quant: str = "fp8",
    include_next_gen: bool = False,
) -> list[dict[str, object]]:
    return _DEFAULT_CALC.compare_all(
        duty_cycle=duty_cycle, quant=quant, include_next_gen=include_next_gen
    )


def break_even_utilization(
    hourly_rate: float, tokens_per_second: float, target_api_cost_per_1m: float
) -> float | None:
    return _DEFAULT_CALC.break_even_utilization(hourly_rate, tokens_per_second, target_api_cost_per_1m)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Infrastructure Cost-Per-Token Calculator")
    parser.add_argument("--hourly-rate", type=float, default=2.20)
    parser.add_argument("--tps", type=float, default=180.0)
    parser.add_argument("--utilization", type=float, default=0.65)
    parser.add_argument("--compare-all", action="store_true")
    parser.add_argument("--include-next-gen", action="store_true")
    parser.add_argument("--quant", choices=list(QUANT_MULTIPLIERS), default="fp8")
    parser.add_argument("--break-even-api-usd", type=float, default=None)
    args = parser.parse_args()

    if args.break_even_api_usd is not None:
        min_util = break_even_utilization(args.hourly_rate, args.tps, args.break_even_api_usd)
        print(
            json.dumps(
                {
                    "hourly_rate": args.hourly_rate,
                    "tps": args.tps,
                    "target_api_cost_per_1m": args.break_even_api_usd,
                    "break_even_utilization": min_util,
                    "achievable": min_util is not None,
                },
                indent=2,
            )
        )
        return

    if args.compare_all:
        print(
            json.dumps(
                compare_presets(args.utilization, args.quant, include_next_gen=args.include_next_gen),
                indent=2,
            )
        )
        return

    res = calculate_token_economics(args.hourly_rate, args.tps, args.utilization)
    print(json.dumps(asdict(res), indent=2))


if __name__ == "__main__":
    main()
