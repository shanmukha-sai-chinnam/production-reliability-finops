# AI Infrastructure System Design: AI Security, Guardrails & LLM Observability

## 1. Defense-in-Depth Security Architecture

```mermaid
flowchart TB
    CLIENT["Tenant Request + Bearer Token"] --> AUTH["Zero-Trust Gateway (AuthN/AuthZ + Token Rate Limit)"]
    AUTH --> GUARD["Async Guardrails (Prompt Injection + PII Redaction)"]
    GUARD -->|"Allowed + Sanitized"| CACHE["Semantic / Prefix KV Cache"]
    CACHE --> MODEL["Verified SafeTensors Model Pod (Non-Root + ReadOnlyFS)"]
    MODEL --> OUT["Egress DLP Scan + Structured Output Validation"]
    OUT --> OTEL["OpenTelemetry -> Langfuse + Prometheus Token Attribution"]
```

## 2. Supply-Chain & Model Artifact Integrity
- **Why Pickle `.bin` / `.pt` Checkpoints Are Unacceptable**: Python `pickle` deserializes arbitrary bytecode via `__reduce__`, executing shell commands inside high-privilege GPU pods the moment `torch.load()` runs—even before any inference request arrives.
- **SafeTensors Binary Verification (`security/safetensors_validator.py`)**:
  - Model registries and init containers verify magic bytes (rejecting `\x80\x02`–`\x80\x05` pickle streams and `PK\x03\x04` zips), enforce header byte bounds (`uint64` LE length prefix), parse strict UTF-8 JSON tensor descriptors (supporting `F4`, `F8_E4M3`, `F8_E8M0`, `BF16`, `C64`), validate non-overlapping `data_offsets` within file size, and check pinned SHA-256 digests before mounting read-only model volumes.
- **Sigstore Keyless Model Signing (`model-signing` v1.0 / `cosign`)**:
  - Training pipelines sign SafeTensors manifests via OIDC ephemeral certificates (Fulcio) logged to Rekor (`sigstore.bundle.v0.3+json`). Serving admission verifies the DSSE in-toto subject digest and OIDC issuer/identity (`model_signing verify ... --identity ... --identity_provider ...`), eliminating long-lived static signing keys.
- **Kubernetes Pod & Network Hardening (`security/k8s-network-policies.yaml`)**: Serving pods run with `allowPrivilegeEscalation: false`, dropped Linux capabilities (`drop: ["ALL"]`), `readOnlyRootFilesystem: true`, and `NetworkPolicy` egress isolation blocking node IMDS (`169.254.169.254`) and lateral cluster access.

## 3. Low-Latency Guardrails Without Serializing TTFT
- Running heavy LLM-based safety classifiers (`Llama-Guard-8B`) inline before prefill adds `40-120 ms` directly to P99 TTFT.
- **Production Pattern (`security/ai-guardrails-middleware.py` & `security/token_rate_limiter.py`)**:
  1. **Tier 1 (`<3 ms` Synchronous Unicode-Normalized Gate)**: Decode **Unicode Tag smuggling (`U+E0000`–`U+E007F`)** ("ASCII smuggling"), apply `NFKC` normalization, strip zero-width/bidi-override formatting characters, run injection/MCP-poisoning regex filters, and redact PII/secrets (`AWS_ACCESS_KEY`, PEM keys, `sk-ant-*`, `hf_*`, `github_pat_*`) *before* reaching provider logs or caches.
  2. **Tier 2 (Parallel / Speculative Audit)**: Fire output toxicity & policy classifiers asynchronously alongside token streaming (`abort stream + mask response` mid-flight if cumulative safety threshold triggers), preserving near-zero TTFT overhead on benign traffic.
  3. **Token-Aware Tenant Quotas**: Rate-limit by **estimated token budget (`RPM + TPM`)** with post-stream token reconciliation (`reconcile_tokens`) so one tenant sending `32K`-context prompts cannot starve 500 tenants sending `200`-token queries.

## 4. OpenTelemetry GenAI, Agent & MCP Semantic Conventions
- Standard HTTP access logs (`200 OK`, `duration_ms`) are blind to model behavior, streaming drops, agent loops, and per-tenant spend.
- Emit OpenTelemetry spans following official `gen_ai.*` & `mcp.*` conventions (`observability/langfuse-instrumentation.py`) into Langfuse + Prometheus:
  - **Core LLM Attributes**: `gen_ai.operation.name` (`chat`), `gen_ai.provider.name` (`vllm`, `openai`, `anthropic` — replacing deprecated `gen_ai.system`), `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.tenant_id`.
  - **Tokens & Latency**: `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.latency.ttft_ms`, `gen_ai.latency.tpot_ms`, `gen_ai.estimated_cost_usd`.
  - **Agent & MCP Spans**: Trace multi-step loops with `invoke_agent` (`gen_ai.agent.name`, `gen_ai.agent.id`) and tool calls with `execute_tool` (`gen_ai.tool.name`, `mcp.method.name`, `mcp.protocol.version`, `mcp.session.id`, `mcp.resource.uri`), propagating W3C `traceparent` inside JSON-RPC `params._meta`.
- **Opt-In Privacy Guard**: Keep `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false` (`capture_content=False`) by default so `gen_ai.input.messages`, `gen_ai.output.messages`, and `gen_ai.system_instructions` are omitted and scrubbed at the OTel Collector (`observability/otel-collector-config.yaml`).

## 5. 3 AM Security Incident Playbook — Compromised API Key / Token Exhaustion Attack
- *Symptom*: Sudden `10x` jump in `vllm_generation_tokens_total` concentrated under a single `tenant_id` issuing recursive `32K` max-token generations (`denial-of-wallet`).
- *Response*:
  1. Inspect per-tenant `TPM` & cache-miss attribution dashboard in Langfuse/Grafana.
  2. Revoke compromised key at gateway + enforce `max_tokens` ceiling per tier.
  3. Audit `gen_ai.*` redaction logs to verify zero credentials leaked into model outputs or caches.
