# Tutorial 02: Agent Sandboxes, MCP Hardening, Durable Replay, OTel Eval Gates & FinOps Auditing

This tutorial covers securing autonomous LLM tool execution, surviving pod preemptions with deterministic replay, enforcing OpenTelemetry GenAI CI evaluation gates, and eliminating GPU/token waste.

---

## End-to-End Agentic Serving & Governance Pipeline

```mermaid
flowchart TB
    CLIENT["Agent Client + OAuth Token"] --> GW["MCP Gateway (RFC 8707 Audience + Rate Limit)"]
    GW --> GUARD["ai-guardrails-middleware.py (NFKC + U+E0000 Tag Block)"]
    GUARD --> DURABLE["durable_agent_runner.py (Event-Sourced WorkflowHistory)"]
    DURABLE --> SANDBOX["k8s-agent-sandbox.yaml (gVisor + IMDS NetworkPolicy)"]
    SANDBOX --> OTEL["otel_genai_evaluator.py (gen_ai.client.inference + eval gate)"]
    OTEL --> FINOPS["goodput_idle_auditor.py (Goodput, Cache Savings and MIG)"]
```

---

## Level 1 (Basics): Isolating Untrusted Tool Execution with Kubernetes `agent-sandbox`

LLM agents that execute generated Python/shell code or inspect untrusted repositories cannot run inside standard Linux containers sharing the host kernel. A container breakout in a cloud cluster exposes node IAM roles via IMDS (`169.254.169.254`) and lateral Kubernetes APIs.

### 1.1 Hardened `SandboxTemplate`, `SandboxWarmPool` & `SandboxClaim`

[security/k8s-agent-sandbox.yaml](../security/k8s-agent-sandbox.yaml) implements the `kubernetes-sigs/agent-sandbox` (`agents.x-k8s.io/v1alpha1`) architecture:
- **`SandboxTemplate` (`untrusted-agent-tool-sandbox`)**:
  - `runtimeClassName: gvisor` intercepts syscalls in user space (`runsc`) rather than passing directly to the host Linux kernel.
  - `automountServiceAccountToken: false` prevents mounting any Kubernetes API bearer token into the sandbox.
  - Restricted `PodSecurity` (`runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`, `seccompProfile: RuntimeDefault`) with a bounded `/tmp` `emptyDir`.
- **`SandboxWarmPool` (`agent-tool-warm-pool`)**: Pre-warms `5` gVisor pods so agent tool calls avoid cold container startup latency.
- **`SandboxClaim` (`mcp-code-exec-claim-001`)**: Leases an isolated sandbox from the warm pool on demand.

### 1.2 Zero-Trust Egress Isolation (`NetworkPolicy`)

The companion `NetworkPolicy` (`isolate-agent-sandbox-egress`) in [security/k8s-agent-sandbox.yaml](../security/k8s-agent-sandbox.yaml) and cluster-wide policies in [security/k8s-network-policies.yaml](../security/k8s-network-policies.yaml):
- Allow ingress **only** from `app.kubernetes.io/component: mcp-gateway` in namespace `agent-orchestrator` on port `8080`.
- Restrict egress to CoreDNS (`kube-system` port `53`) and external HTTPS (`443`) while explicitly denying `169.254.169.254/32` (EC2 IMDS), `169.254.0.0/16`, and RFC 1918 cluster internal CIDRs (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`).

---

## Level 2 (Intermediate): Hardening MCP Gateways & Durable Agent Replay

### 2.1 RFC 8707 Audience Binding & Unicode Tool-Poisoning Defense

Hardening Model Context Protocol (MCP) gateways requires defending both **OAuth token scope** and **prompt/tool-schema payloads**:
1. **RFC 8707 Resource Indicators (Audience Binding)**: Require clients to bind OAuth 2.0 access tokens to the exact MCP server URI via the `resource` parameter and validate `aud` on every `tools/call`. This prevents a compromised low-trust MCP tool from replaying an upstream bearer token against a privileged deployment MCP server ("confused deputy" attack).
2. **Unicode Normalization & Tag-Smuggling Defense**: Malicious tool descriptions or RAG documents hide instructions using invisible **Unicode Tags (`U+E0000`–`U+E007F`)** or homoglyph/bidi overrides. [security/ai-guardrails-middleware.py](../security/ai-guardrails-middleware.py) decodes Unicode Tags, normalizes via `NFKC`, strips invisible characters, blocks injection signatures, and redacts leaked credentials (`AWS_ACCESS_KEY`, PEM keys, `sk-ant-*`, `hf_*`) before requests enter model context or traces.
3. **Model Artifact Integrity**: Before any model or LoRA adapter mounts into serving pods, [security/safetensors_validator.py](../security/safetensors_validator.py) rejects pickle magic bytes and validates SafeTensors headers plus Sigstore keyless OIDC/Rekor bundles.
4. **Full Gateway Enforcement**: [security/gateway_pipeline.py](../security/gateway_pipeline.py) and [security/token_rate_limiter.py](../security/token_rate_limiter.py) enforce per-tenant `RPM + TPM` token buckets with post-stream reconciliation.

### 2.2 Temporal-Style Durable Execution Across Pod Preemptions

Long-running multi-step agent workflows (plan -> deploy canary via MCP -> evaluate -> promote) frequently span Spot node preemptions or OOM kills. Re-running from scratch duplicates side-effecting tool calls (double deployments, double charges).

[spot/durable_agent_runner.py](../spot/durable_agent_runner.py) provides deterministic, event-sourced durability:
- Appends immutable events (`WORKFLOW_STARTED`, `ACTIVITY_SCHEDULED`, `ACTIVITY_COMPLETED`, `PREEMPTION_CHECKPOINTED`, `WORKFLOW_RESUMED`, `WORKFLOW_COMPLETED`) to `WorkflowHistory` and persists atomically via `fsync` + `os.replace()`.
- Assigns every step a deterministic `idempotency_key` (`{workflow_id}:{index}:{step_id}`).
- On recovery after a simulated preemption, `DurableAgentRunner` checks step order determinism (`NonDeterministicReplayError` on workflow code drift), satisfies already-completed steps directly from `WorkflowHistory` without calling `step.fn`, and executes only remaining steps.

---

## Level 3 (Advanced): OTel GenAI CI Evaluation Gates & FinOps Auditing

### 3.1 Emitting `gen_ai.client.inference` & `gen_ai.evaluation.result`

Before promoting a quantized (`FP8` / `NVFP4`) or speculative-decoding model variant over a `BF16` baseline, CI must verify there are no silent regressions in faithfulness, answer quality, tail latency, or token cost.

[observability/otel_genai_evaluator.py](../observability/otel_genai_evaluator.py) complements [observability/langfuse-instrumentation.py](../observability/langfuse-instrumentation.py) and [observability/otel-collector-config.yaml](../observability/otel-collector-config.yaml):
- Emits **`gen_ai.client.inference`** spans carrying:
  - `gen_ai.client.inference.time_to_first_chunk` (seconds)
  - `gen_ai.client.inference.time_per_output_chunk` (seconds)
  - `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`
- Emits **`gen_ai.evaluation.result`** events (`gen_ai.evaluation.name`, `gen_ai.evaluation.score.value`, `gen_ai.evaluation.score.label`, `gen_ai.evaluation.explanation`, linked by `gen_ai.response.id`).
- Runs `GenAIEvaluationGate.evaluate_rollout()` to fail CI (`exit 1`) whenever candidate faithfulness, quality, TTFT/TPOT latency, or cost regresses beyond configured thresholds.

### 3.2 Goodput/MFU, Cached-Token Savings & Idle-GPU Right-Sizing

Raw GPU allocation metrics hide three major sources of cloud waste: low effective Goodput (from Spot restart churn), unattributed prompt-cache discounts, and idle/fragmented GPUs (`GPU_UTIL < 15%`).

[finops/goodput_idle_auditor.py](../finops/goodput_idle_auditor.py) pairs with [finops/opencost-values.yaml](../finops/opencost-values.yaml) and [finops/cost-per-token-calculator.py](../finops/cost-per-token-calculator.py) to audit:
- **Effective Goodput / MFU**: $\text{Goodput MFU} = (\text{achieved TFLOPs} / \text{peak TFLOPs}) \times \text{productive\_time\_ratio}$.
- **Cached vs Uncached Prompt Cost**: Separates `cache_read.input_tokens` from uncached prompt tokens to quantify real KV/prefix-cache dollar savings.
- **Idle & Fragmented GPU Actions**: Detects `GPU_UTIL < 15%` or `< 25%` VRAM occupancy and recommends hardware-isolated **MIG** slices (`nvidia.com/mig-1g.10gb` / `2g.20gb`), **HAMi fractional vGPU** (`nvidia.com/gpumem` + `nvidia.com/gpucores`), or **GPU time-slicing**.

---

## Failure & Verification Drills

### Drill 1: Validate `agent-sandbox` Security & IMDS/CIDR Egress Isolation

```bash
# Validate YAML schemas and zero HIGH/CRITICAL Trivy misconfigurations
kubeconform -strict -ignore-missing-schemas -summary spot/spot-termination-handler.yaml security/
trivy config --skip-version-check --exit-code 1 --severity HIGH,CRITICAL security/
```

### Drill 2: Simulate Pod Preemption Mid-MCP-Chain & Verify Exactly-Once Execution

```bash
python3 spot/durable_agent_runner.py --demo
```

Verify that `replayed_steps` contains `["plan_rollout", "mcp_deploy_canary"]`, `executed_steps` contains `["verify_otel_eval", "mcp_promote_release"]`, and `side_effect_counts` is `1` for every side-effecting step.

### Drill 3: Gate a Regressed Quantized Model in CI

```bash
# Passing FP8 + speculative candidate vs BF16 baseline (exit 0)
python3 observability/otel_genai_evaluator.py --demo

# Regressed candidate failing faithfulness, latency, and cost checks (exit 1)
python3 observability/otel_genai_evaluator.py --simulate-regression
```

### Drill 4: Audit Cluster Goodput, Cache Savings & Idle-GPU MIG/HAMi Opportunities

```bash
python3 finops/goodput_idle_auditor.py --demo
```

Inspect `total_cache_savings_usd`, `low_goodput_workloads`, and per-workload `recommendation.strategy` (`mig`, `hami_fractional_vgpu`, `time_slicing`).
