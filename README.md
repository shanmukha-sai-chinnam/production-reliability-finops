# Production Reliability, FinOps & AI Security

Operational resiliency, Spot GPU fault-tolerance, multi-region failover, cost-per-token unit economics, OpenTelemetry + Langfuse observability, AI security guardrails, and system design architecture guides.

---

## Architecture

```mermaid
flowchart TB
    subgraph InferencePath["Serving Resilience, Observability & Security"]
        CLIENT["Client Traffic"] --> GUARD["ai-guardrails-middleware.py\nPII Redaction & Injection Filter"]
        GUARD --> ROUTER["multi-region-envoy-failover.yaml\nus-east-1 (P0) / us-west-2 (P1)"]
        ROUTER --> SERVE["Serving Namespace\nIsolated via NetworkPolicy"]
        SERVE --> OTEL["otel-collector-config.yaml\nOTLP to Prometheus & Langfuse"]
        OTEL --> FINOPS["cost-per-token-calculator.py\nOpenCost GPU Attribution"]
    end

    subgraph TrainingPath["Spot Fault-Tolerance & Chaos Triage"]
        SPOT["spot-termination-handler.yaml\nNTH v1.25 IMDSv2 (120s) + SIGTERM"] --> CKPT["async_checkpoint_manager.py\nIMDSv2 Poller + Atomic SHA-256"]
        CKPT --> CHAOS["straggler_detector.py\nXID / SDC / NCCL RAS Triage"]
    end

    FINOPS ~~~ SPOT
```

---

## Repository Structure

```
production-reliability-finops/
├── tutorials/
│   ├── README.md                                 # Progressive Level 1 -> Level 3 curriculum index
│   ├── 01-spot-chaos-sdc-failover.md             # Spot IMDSv2, XID/SDC/NCCL RAS triage & multi-region failover
│   └── 02-agent-sandbox-otel-evals-finops.md     # K8s gVisor agent-sandbox, durable replay, OTel eval gates & FinOps
├── spot/
│   ├── spot-termination-handler.yaml             # AWS Node Termination Handler v1.25 DaemonSet (IMDSv2 + 120s grace)
│   ├── async_checkpoint_manager.py               # IMDSv2 poller + SIGTERM trap + fsync atomic SHA-256 checkpointer
│   ├── straggler_detector.py                     # Fleet median step latency, NCCL RAS, XID & SDC remediation
│   └── durable_agent_runner.py                   # Temporal-style deterministic durable agent workflow & replay engine
├── failover/
│   ├── multi-region-envoy-failover.yaml          # Envoy active-passive cluster + /health probes + outlier detection
│   └── health_probe_router.py                    # EWMA latency + exponential-backoff circuit-breaker router
├── finops/
│   ├── cost-per-token-calculator.py              # $/1M token calculator + A10G/A100/H100 + H200/B200/GB200 NVFP4
│   ├── goodput_idle_auditor.py                   # Goodput/MFU, cache_read savings & idle-GPU MIG/HAMi auditor
│   └── opencost-values.yaml                      # OpenCost Helm values + DCGM pod-level GPU chargebacks
├── observability/
│   ├── otel-collector-config.yaml                # OTLP gRPC/HTTP -> Prometheus + Langfuse pipeline + privacy scrub
│   ├── langfuse-instrumentation.py               # Official OTel GenAI + Agent + MCP span builder (opt-in capture)
│   └── otel_genai_evaluator.py                   # OTel gen_ai.client.inference + gen_ai.evaluation.result CI gate
├── security/
│   ├── ai-guardrails-middleware.py               # Unicode NFKC + Tag-smuggling (U+E0000) + injection & PII filter
│   ├── safetensors_validator.py                  # SafeTensors validator (anti-pickle) + Sigstore keyless bundle gate
│   ├── token_rate_limiter.py                     # Per-tenant RPM + TPM dual token-bucket rate limiter & reconciler
│   ├── gateway_pipeline.py                       # End-to-end gateway pipeline (rate limit -> guardrails -> failover -> OTel/FinOps)
│   ├── k8s-network-policies.yaml                 # Zero-trust NetworkPolicies isolating serving, storage, Ray & IMDS
│   └── k8s-agent-sandbox.yaml                    # K8s agent-sandbox (gVisor) SandboxTemplate/WarmPool/Claim + IMDS egress block
├── interview-prep/
│   ├── 01-gpu-cluster-architecture.md
│   ├── 02-llm-serving-latency-tradeoffs.md
│   ├── 03-distributed-training-fsdp-ray.md
│   ├── 04-fault-tolerance-finops-design.md
│   └── 05-ai-security-observability-guardrails.md
├── tests/
│   ├── test_phase4.py                            # Automated tests for Spot, failover, FinOps, OTel, guardrails
│   ├── test_e2e_ops.py                           # End-to-end gateway pipeline, failover, TPM exhaustion & CLI tests
│   └── test_agent_sandbox_and_evals.py           # Tests for agent-sandbox YAML, durable replay, OTel gate, auditor & tutorials
├── justfile
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## Verification

```bash
# Lint & run unit tests
uv run --no-project --with pyyaml --with ruff ruff check .
uv run --no-project --with pytest pytest -v tests/

# Validate all YAML manifests
python3 -c 'import pathlib, yaml; [list(yaml.safe_load_all(p.read_text())) for p in list(pathlib.Path(".").rglob("*.yaml")) + list(pathlib.Path(".").rglob("*.yml")) if ".git" not in p.parts]'

# Compare H200/B200/GB200 NVFP4 & Spot token economics across AWS GPU instances
python3 finops/cost-per-token-calculator.py --compare-all --include-next-gen --quant nvfp4

# Run durable replay, OTel CI evaluation gate & Goodput/idle-GPU audits
python3 spot/durable_agent_runner.py --demo
python3 observability/otel_genai_evaluator.py --demo
python3 finops/goodput_idle_auditor.py --demo
```

---

## Documentation Index

- [Progressive Tutorials Index (Level 1 -> Level 3 + Drills)](tutorials/README.md)
- [Tutorial 01: Spot Chaos, SDC Triage & Multi-Region Failover](tutorials/01-spot-chaos-sdc-failover.md)
- [Tutorial 02: Agent Sandbox, OTel Eval Gates & FinOps Auditing](tutorials/02-agent-sandbox-otel-evals-finops.md)
- [Chaos Engineering, Silent Data Corruption & Supply-Chain Security](docs/chaos-sdc-and-supply-chain.md)
- [Interview Guide: GPU Cluster Architecture](interview-prep/01-gpu-cluster-architecture.md)
- [Interview Guide: LLM Serving Latency Tradeoffs](interview-prep/02-llm-serving-latency-tradeoffs.md)
- [Interview Guide: Distributed Training with FSDP & Ray](interview-prep/03-distributed-training-fsdp-ray.md)
- [Interview Guide: Fault Tolerance & FinOps Design](interview-prep/04-fault-tolerance-finops-design.md)
- [Interview Guide: AI Security, Observability & Guardrails](interview-prep/05-ai-security-observability-guardrails.md)
