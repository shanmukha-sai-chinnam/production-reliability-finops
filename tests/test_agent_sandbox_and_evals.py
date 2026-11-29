from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from finops.goodput_idle_auditor import (
    GoodputIdleAuditor,
    WorkloadTelemetry,
    compute_cached_token_savings,
)
from observability.otel_genai_evaluator import (
    GenAIEvaluationGate,
    InferenceSample,
    build_client_inference_span,
    run_ci_gate_demo,
)
from spot.durable_agent_runner import (
    DurableAgentRunner,
    NonDeterministicReplayError,
    SimulatedPreemptionError,
    WorkflowStep,
    run_preemption_demo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val == "true":
        return True
    if val == "false":
        return False
    if val in {"null", "~"}:
        return None
    if val == "{}":
        return {}
    if val == "[]":
        return []
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_parse_scalar(part) for part in inner.split(",")] if inner else []
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+", val):
        return float(val)
    return val


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line


def _parse_yaml_block(tokens: list[tuple[int, str]], idx: int, min_indent: int) -> tuple[Any, int]:
    if idx >= len(tokens):
        return {}, idx
    _, first = tokens[idx]
    if first.startswith("- ") or first == "-":
        seq: list[Any] = []
        seq_indent = tokens[idx][0]
        while idx < len(tokens) and tokens[idx][0] == seq_indent:
            cur = tokens[idx][1]
            if not (cur.startswith("- ") or cur == "-"):
                break
            after = cur[1:].strip()
            idx += 1
            if not after:
                item, idx = _parse_yaml_block(tokens, idx, seq_indent + 1)
                seq.append(item)
            elif ":" in after and not after.startswith(('"', "'")):
                k, v = after.split(":", 1)
                item_dict: dict[str, Any] = {}
                if v.strip():
                    item_dict[k.strip()] = _parse_scalar(v)
                else:
                    nested, idx = _parse_yaml_block(tokens, idx, seq_indent + 2)
                    item_dict[k.strip()] = nested
                if idx < len(tokens) and tokens[idx][0] >= seq_indent + 2:
                    extra, idx = _parse_yaml_block(tokens, idx, seq_indent + 2)
                    if isinstance(extra, dict):
                        item_dict.update(extra)
                seq.append(item_dict)
            else:
                seq.append(_parse_scalar(after))
        return seq, idx

    mapping: dict[str, Any] = {}
    map_indent = tokens[idx][0]
    while idx < len(tokens) and tokens[idx][0] >= min_indent:
        cur_indent, cur = tokens[idx]
        if cur_indent != map_indent or cur.startswith("- "):
            break
        key, val = cur.split(":", 1)
        key = key.strip()
        val = val.strip()
        idx += 1
        if val:
            mapping[key] = _parse_scalar(val)
        elif idx < len(tokens) and (
            tokens[idx][0] > map_indent
            or (tokens[idx][0] == map_indent and tokens[idx][1].startswith("- "))
        ):
            nested_min = map_indent if tokens[idx][1].startswith("- ") else map_indent + 1
            nested, idx = _parse_yaml_block(tokens, idx, nested_min)
            mapping[key] = nested
        else:
            mapping[key] = {}
    return mapping, idx


def _stdlib_load_yaml_docs(text: str) -> list[dict[str, Any]]:
    """Minimal stdlib YAML parser fallback for Kubernetes manifests when PyYAML is absent."""
    docs: list[dict[str, Any]] = []
    raw_docs = re.split(r"(?m)^---\s*$", text)

    for raw_doc in raw_docs:
        tokens: list[tuple[int, str]] = []
        for raw_line in raw_doc.splitlines():
            cleaned = _strip_yaml_comment(raw_line).rstrip()
            if not cleaned.strip():
                continue
            indent = len(cleaned) - len(cleaned.lstrip(" "))
            tokens.append((indent, cleaned.strip()))
        if not tokens:
            continue

        parsed, _ = _parse_yaml_block(tokens, 0, 0)
        if isinstance(parsed, dict) and parsed:
            docs.append(parsed)
    return docs


def _load_yaml_docs(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]

        return [doc for doc in yaml.safe_load_all(text) if isinstance(doc, dict)]
    except ModuleNotFoundError:
        return _stdlib_load_yaml_docs(text)


def test_k8s_agent_sandbox_manifest_security_and_imds_isolation():
    manifest = REPO_ROOT / "security" / "k8s-agent-sandbox.yaml"
    docs = _load_yaml_docs(manifest)
    assert len(docs) == 5

    by_kind = {doc["kind"]: doc for doc in docs}
    assert {
        "Namespace",
        "SandboxTemplate",
        "SandboxWarmPool",
        "SandboxClaim",
        "NetworkPolicy",
    }.issubset(by_kind.keys())

    tpl = by_kind["SandboxTemplate"]
    assert tpl["apiVersion"] == "agents.x-k8s.io/v1alpha1"
    pod_spec = tpl["spec"]["podTemplate"]["spec"]
    assert pod_spec["runtimeClassName"] == "gvisor"
    assert pod_spec["automountServiceAccountToken"] is False
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"

    container = pod_spec["containers"][0]
    sec = container["securityContext"]
    assert sec["allowPrivilegeEscalation"] is False
    assert sec["readOnlyRootFilesystem"] is True
    assert sec["runAsNonRoot"] is True
    assert "ALL" in sec["capabilities"]["drop"]
    assert sec["seccompProfile"]["type"] == "RuntimeDefault"

    warm_pool = by_kind["SandboxWarmPool"]
    claim = by_kind["SandboxClaim"]
    assert warm_pool["apiVersion"] == "agents.x-k8s.io/v1alpha1"
    assert warm_pool["spec"]["replicas"] >= 1
    assert warm_pool["spec"]["sandboxTemplateRef"]["name"] == tpl["metadata"]["name"]
    assert claim["apiVersion"] == "agents.x-k8s.io/v1alpha1"
    assert claim["spec"]["sandboxTemplateRef"]["name"] == tpl["metadata"]["name"]

    netpol = by_kind["NetworkPolicy"]
    assert netpol["apiVersion"] == "networking.k8s.io/v1"
    assert set(netpol["spec"]["policyTypes"]) == {"Ingress", "Egress"}
    except_cidrs: set[str] = set()
    for rule in netpol["spec"]["egress"]:
        for dest in rule.get("to", []):
            ip_block = dest.get("ipBlock")
            if ip_block:
                except_cidrs.update(ip_block.get("except", []))
    assert {"169.254.169.254/32", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"}.issubset(
        except_cidrs
    )


def test_durable_agent_runner_crash_and_exactly_once_replay(tmp_path: Path):
    side_effects = {"deploy_mcp": 0, "promote_mcp": 0}

    def step_plan(ctx: dict[str, Any]) -> dict[str, Any]:
        return {"plan_id": f"plan-{ctx['release']}"}

    def step_deploy(ctx: dict[str, Any]) -> dict[str, Any]:
        side_effects["deploy_mcp"] += 1
        return {"deployment_id": f"dep-{ctx['plan_id']}", "deploy_key": ctx["idempotency_key"]}

    def step_promote(ctx: dict[str, Any]) -> dict[str, Any]:
        side_effects["promote_mcp"] += 1
        return {"promoted_id": ctx["deployment_id"]}

    steps = [
        WorkflowStep("plan", "Plan", step_plan, side_effecting=False),
        WorkflowStep("deploy_mcp", "Deploy MCP", step_deploy, side_effecting=True),
        WorkflowStep("promote_mcp", "Promote MCP", step_promote, side_effecting=True),
    ]

    runner1 = DurableAgentRunner(history_dir=tmp_path)
    with pytest.raises(SimulatedPreemptionError):
        runner1.run(
            "wf-test-01",
            steps,
            initial_context={"release": "v2"},
            crash_after_step="deploy_mcp",
        )
    assert side_effects == {"deploy_mcp": 1, "promote_mcp": 0}

    # New runner simulates pod restart from persisted WorkflowHistory
    runner2 = DurableAgentRunner(history_dir=tmp_path)
    resumed = runner2.run("wf-test-01", steps, initial_context={"release": "v2"})
    assert resumed.status == "completed"
    assert resumed.replayed_steps == ["plan", "deploy_mcp"]
    assert resumed.executed_steps == ["promote_mcp"]
    assert side_effects == {"deploy_mcp": 1, "promote_mcp": 1}
    assert resumed.outputs["promote_mcp"]["promoted_id"] == "dep-plan-v2"

    # Altered step order on replay must trigger NonDeterministicReplayError
    drifted_steps = [
        WorkflowStep("plan", "Plan", step_plan),
        WorkflowStep("promote_mcp", "Promote MCP", step_promote),
    ]
    with pytest.raises(NonDeterministicReplayError):
        runner2.run("wf-test-01", drifted_steps, initial_context={"release": "v2"})

    demo = run_preemption_demo(history_dir=tmp_path / "demo")
    assert demo["resumed_status"] == "completed"
    assert demo["side_effect_counts"] == {"mcp_deploy_canary": 1, "mcp_promote_release": 1}


def test_otel_genai_evaluator_spans_events_and_regression_gate():
    sample = InferenceSample(
        sample_id="s1",
        model="llama-3.3-70b-fp8",
        quantization="fp8",
        input_tokens=4000,
        output_tokens=250,
        cache_read_input_tokens=3000,
        time_to_first_chunk_sec=0.065,
        time_per_output_chunk_sec=0.011,
        faithfulness_score=0.93,
        quality_score=0.91,
    )
    span = build_client_inference_span(sample)
    assert span.name == "gen_ai.client.inference"
    assert span.attributes["gen_ai.client.inference.time_to_first_chunk"] == 0.065
    assert span.attributes["gen_ai.client.inference.time_per_output_chunk"] == 0.011
    assert span.attributes["gen_ai.usage.input_tokens"] == 4000
    assert span.attributes["gen_ai.usage.output_tokens"] == 250
    assert span.attributes["gen_ai.usage.cache_read.input_tokens"] == 3000

    passing = run_ci_gate_demo(simulate_regression=False)
    assert passing.passed is True
    assert passing.failed_checks == []
    assert len(passing.evaluation_events) == 4
    for ev in passing.evaluation_events:
        assert ev.event_name == "gen_ai.evaluation.result"
        assert ev.attributes["gen_ai.evaluation.score.label"] == "pass"
        assert "gen_ai.evaluation.name" in ev.attributes

    failing = run_ci_gate_demo(simulate_regression=True)
    assert failing.passed is False
    assert {"faithfulness", "quality", "latency", "cost"}.issubset(set(failing.failed_checks))
    labels = {
        ev.attributes["gen_ai.evaluation.name"]: ev.attributes["gen_ai.evaluation.score.label"]
        for ev in failing.evaluation_events
    }
    assert all(label == "fail" for label in labels.values())

    # Direct cost-only regression rejection check via GenAIEvaluationGate
    gate = GenAIEvaluationGate()
    expensive_candidate = [
        InferenceSample(
            sample_id="c-exp",
            model="cand",
            quantization="spec",
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=0,
            time_to_first_chunk_sec=0.08,
            time_per_output_chunk_sec=0.02,
            faithfulness_score=0.95,
            quality_score=0.94,
            cost_usd=0.01,
        )
    ]
    cheap_baseline = [
        InferenceSample(
            sample_id="b-cheap",
            model="base",
            quantization="bf16",
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=800,
            time_to_first_chunk_sec=0.08,
            time_per_output_chunk_sec=0.02,
            faithfulness_score=0.94,
            quality_score=0.93,
            cost_usd=0.002,
        )
    ]
    cost_fail = gate.evaluate_rollout(cheap_baseline, expensive_candidate)
    assert cost_fail.passed is False
    assert "cost" in cost_fail.failed_checks


def test_goodput_idle_auditor_cache_savings_and_right_sizing():
    cached_wl = WorkloadTelemetry(
        workload_id="vllm-cached",
        namespace="serving",
        gpu_type="H100-80GB",
        gpu_count=1,
        hourly_cost_per_gpu_usd=6.88,
        gpu_util_pct=75.0,
        vram_used_gb=65.0,
        vram_total_gb=80.0,
        achieved_tflops=480.0,
        peak_tflops=989.5,
        productive_time_ratio=0.98,
        input_tokens=10_000_000,
        cache_read_input_tokens=8_000_000,
        output_tokens=1_000_000,
    )
    tok = compute_cached_token_savings(cached_wl)
    assert tok.uncached_input_tokens == 2_000_000
    assert tok.cache_hit_ratio == 0.8
    assert tok.actual_cost_usd < tok.uncached_baseline_cost_usd
    assert tok.cache_savings_usd == pytest.approx(1.44, rel=1e-4)

    idle_h100 = WorkloadTelemetry(
        workload_id="idle-h100",
        namespace="serving",
        gpu_type="H100-80GB",
        gpu_count=1,
        hourly_cost_per_gpu_usd=6.88,
        gpu_util_pct=9.5,
        vram_used_gb=8.0,
        vram_total_gb=80.0,
        achieved_tflops=40.0,
        peak_tflops=989.5,
        productive_time_ratio=0.95,
    )
    idle_a10g = WorkloadTelemetry(
        workload_id="idle-a10g",
        namespace="staging",
        gpu_type="A10G-24GB",
        gpu_count=1,
        hourly_cost_per_gpu_usd=1.21,
        gpu_util_pct=12.0,
        vram_used_gb=4.0,
        vram_total_gb=24.0,
        achieved_tflops=10.0,
        peak_tflops=125.0,
    )
    idle_nb = WorkloadTelemetry(
        workload_id="idle-notebook",
        namespace="notebooks",
        gpu_type="A10G-24GB",
        gpu_count=1,
        hourly_cost_per_gpu_usd=1.21,
        gpu_util_pct=5.0,
        vram_used_gb=3.0,
        vram_total_gb=24.0,
        achieved_tflops=4.0,
        peak_tflops=125.0,
        workload_kind="interactive",
    )

    report = GoodputIdleAuditor().audit_cluster([cached_wl, idle_h100, idle_a10g, idle_nb])
    assert report.idle_or_fragmented_workloads == 3
    assert report.estimated_hourly_savings_usd > 0.0
    assert report.total_cache_savings_usd == pytest.approx(1.44, rel=1e-4)

    by_id = {f.workload_id: f for f in report.findings}
    assert by_id["vllm-cached"].recommendation.strategy == "none"
    assert by_id["idle-h100"].recommendation.strategy == "mig"
    assert "mig-1g.10gb" in by_id["idle-h100"].recommendation.target_profile
    assert by_id["idle-a10g"].recommendation.strategy == "hami_fractional_vgpu"
    assert by_id["idle-notebook"].recommendation.strategy == "time_slicing"


def test_tutorials_links_and_mermaid_syntax():
    md_files = sorted((REPO_ROOT / "tutorials").glob("*.md")) + [REPO_ROOT / "README.md"]
    assert len(md_files) >= 4

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    mermaid_re = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
    html_tag_re = re.compile(r"<\s*/?\s*(br|b|i|em|strong|span|div)\b[^>]*>", re.IGNORECASE)
    unquoted_paren_label_re = re.compile(r"\[[^\"\]]*[()][^\"\]]*\]")

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")

        # Strip fenced code blocks before checking markdown links
        text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for target in link_re.findall(text_no_code):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0]
            resolved = (md_path.parent / rel).resolve()
            assert resolved.exists(), f"Broken link {target!r} in {md_path}"

        for block in mermaid_re.findall(text):
            assert not html_tag_re.search(block), f"HTML tag found in Mermaid block in {md_path}"
            for line in block.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("%%"):
                    continue
                # Ensure bracket node labels containing parentheses are quoted: id["... (...)"]
                assert not unquoted_paren_label_re.search(stripped), (
                    f"Unquoted parentheses in Mermaid label in {md_path}: {stripped!r}"
                )


def test_new_cli_entrypoints():
    durable_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "spot" / "durable_agent_runner.py"), "--demo"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    durable_out = json.loads(durable_proc.stdout)
    assert durable_out["resumed_status"] == "completed"
    assert durable_out["side_effect_counts"]["mcp_deploy_canary"] == 1

    eval_pass = subprocess.run(
        [sys.executable, str(REPO_ROOT / "observability" / "otel_genai_evaluator.py"), "--demo"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(eval_pass.stdout)["passed"] is True

    eval_fail = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "observability" / "otel_genai_evaluator.py"),
            "--simulate-regression",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_fail.returncode == 1
    assert json.loads(eval_fail.stdout)["passed"] is False

    auditor_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "finops" / "goodput_idle_auditor.py"), "--demo"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    auditor_out = json.loads(auditor_proc.stdout)
    assert auditor_out["idle_or_fragmented_workloads"] >= 2
    assert auditor_out["total_cache_savings_usd"] > 0.0
