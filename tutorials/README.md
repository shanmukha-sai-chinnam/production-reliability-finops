# Progressive Tutorials: Production Reliability, Agent Infra, Observability & FinOps

Hands-on curriculum taking engineers from **Level 1 (Basics)** through **Level 2 (Intermediate)** to **Level 3 (Advanced + Chaos Failure Drills)** using runnable components in this repository.

---

## Learning Progression

```mermaid
flowchart LR
    L1["Level 1: Basics (Spot Checkpoints and Sandbox Isolation)"] --> L2["Level 2: Intermediate (SDC Triage, MCP Guardrails and Durable Replay)"]
    L2 --> L3["Level 3: Advanced (Multi-Region Failover, OTel Eval Gates and FinOps Audits)"]
    L3 --> DRILLS["Chaos and Failure Drills (Preemption, Regression Gate and Idle GPU)"]
```

---

## Tutorial Modules

| Track | Level Coverage | Core Focus | Guide |
| :--- | :--- | :--- | :--- |
| **Track 01** | Level 1 → Level 3 | Spot IMDSv2 120s preemption, atomic `fsync` checkpoints, XID/SDC/NCCL RAS triage, multi-region Envoy failover | [Tutorial 01: Spot Chaos, SDC Triage & Multi-Region Failover](01-spot-chaos-sdc-failover.md) |
| **Track 02** | Level 1 → Level 3 | Kubernetes `agent-sandbox` (gVisor), RFC 8707 MCP hardening, durable workflow replay, OTel GenAI CI eval gates, FinOps Goodput & idle-GPU audits | [Tutorial 02: Agent Sandbox, OTel Eval Gates & FinOps Auditing](02-agent-sandbox-otel-evals-finops.md) |

---

## Curriculum Map Across Repository Modules

### Level 1 — Foundations (Spot Preemption, Guardrails & Sandboxing)
- **Spot Termination & Emergency Checkpointing**:
  - [spot/spot-termination-handler.yaml](../spot/spot-termination-handler.yaml) — AWS Node Termination Handler v1.25 DaemonSet (`IMDSv2`, `120s` grace, hostNetwork 1-hop limit).
  - [spot/async_checkpoint_manager.py](../spot/async_checkpoint_manager.py) — `ImdsSpotMonitor`, Young-Daly cadence, `SIGTERM` trap, and atomic SHA-256 checkpoint flushing.
- **Zero-Trust Network & Agent Pod Isolation**:
  - [security/k8s-network-policies.yaml](../security/k8s-network-policies.yaml) — Serving, Ray, and training isolation blocking EC2 IMDS (`169.254.169.254/32`).
  - [security/k8s-agent-sandbox.yaml](../security/k8s-agent-sandbox.yaml) — `agents.x-k8s.io/v1alpha1` `SandboxTemplate`, `SandboxWarmPool`, and `SandboxClaim` on `gvisor` with restricted `PodSecurity` and IMDS/CIDR egress block.
- **Unit Economics Foundations**:
  - [finops/cost-per-token-calculator.py](../finops/cost-per-token-calculator.py) — Blended/prompt/completion `$/1M` token economics across A10G/A100/H100 and H200/B200/GB200 NVFP4.

### Level 2 — Intermediate (Hardware Chaos, Supply Chain & Durable Execution)
- **XID, Silent Data Corruption (SDC) & Straggler Triage**:
  - [spot/straggler_detector.py](../spot/straggler_detector.py) — Fleet-median latency (`>1.25x`), NVLink/RoCE busbw (`<70%`), NCCL RAS mismatch, and XID severity routing.
  - [docs/chaos-sdc-and-supply-chain.md](../docs/chaos-sdc-and-supply-chain.md) — Hardware fault taxonomy, SafeTensors vs pickle, and Sigstore keyless bundles.
- **AI Gateway Security & Supply-Chain Integrity**:
  - [security/ai-guardrails-middleware.py](../security/ai-guardrails-middleware.py) — NFKC normalization, `U+E0000`–`U+E007F` Unicode Tag decoding, prompt-injection & PII redaction.
  - [security/safetensors_validator.py](../security/safetensors_validator.py) — Anti-pickle header validation and Sigstore keyless bundle verification.
  - [security/token_rate_limiter.py](../security/token_rate_limiter.py) — Per-tenant RPM + TPM dual token bucket with post-stream reconciliation.
- **Temporal-Style Durable Agent Replay**:
  - [spot/durable_agent_runner.py](../spot/durable_agent_runner.py) — Event-sourced `WorkflowHistory`, step idempotency keys, and crash/preemption replay without re-running side-effecting MCP calls.

### Level 3 — Advanced (Multi-Region Resilience, OTel CI Gates & FinOps Auditing)
- **Multi-Region Failover & Gateway Orchestration**:
  - [failover/multi-region-envoy-failover.yaml](../failover/multi-region-envoy-failover.yaml) — Active-passive Priority 0/1 cluster with `healthy_panic_threshold: 0.0` and outlier ejection.
  - [failover/health_probe_router.py](../failover/health_probe_router.py) — EWMA latency and exponential-backoff circuit-breaker router.
  - [security/gateway_pipeline.py](../security/gateway_pipeline.py) — Full gateway request pipeline combining rate limiting, guardrails, failover, OTel, and FinOps.
- **OpenTelemetry GenAI Telemetry & CI Evaluation Gates**:
  - [observability/otel-collector-config.yaml](../observability/otel-collector-config.yaml) — OTLP collector pipeline with privacy scrubbing to Prometheus and Langfuse.
  - [observability/langfuse-instrumentation.py](../observability/langfuse-instrumentation.py) — `gen_ai.*` and `mcp.*` trace context propagation (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false`).
  - [observability/otel_genai_evaluator.py](../observability/otel_genai_evaluator.py) — `gen_ai.client.inference` spans and `gen_ai.evaluation.result` CI regression gate for quantized/speculative rollouts.
- **Cluster FinOps & Right-Sizing**:
  - [finops/opencost-values.yaml](../finops/opencost-values.yaml) — OpenCost + DCGM GPU pod-level chargeback configuration.
  - [finops/goodput_idle_auditor.py](../finops/goodput_idle_auditor.py) — Effective Goodput/MFU auditing, `cache_read.input_tokens` prompt savings, and MIG / HAMi / time-slicing right-sizing.

---

## System Design Interview Guides

Reinforce architectural tradeoffs after completing the hands-on tutorials:
- [01 — GPU Cluster Architecture](../interview-prep/01-gpu-cluster-architecture.md)
- [02 — LLM Serving Latency Tradeoffs](../interview-prep/02-llm-serving-latency-tradeoffs.md)
- [03 — Distributed Training with FSDP & Ray](../interview-prep/03-distributed-training-fsdp-ray.md)
- [04 — Fault Tolerance & FinOps Design](../interview-prep/04-fault-tolerance-finops-design.md)
- [05 — AI Security, Observability & Guardrails](../interview-prep/05-ai-security-observability-guardrails.md)
