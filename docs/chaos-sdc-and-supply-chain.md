# Chaos Engineering, Silent Data Corruption (SDC) & Supply-Chain Security

## 1. Silent Data Corruption (SDC), XID Faults & NCCL RAS Remediation

At scale (512+ GPUs), hardware faults manifest in two ways:
- **Hard Faults (NVIDIA XID Errors)**:
  - `XID 31`: GPU memory MMU page fault (application illegal memory access or bad HBM cell).
  - `XID 43` / `XID 94`: Contained GPU context reset or contained ECC error (restart affected workload; schedule deferred reset).
  - `XID 48` / `XID 95` / `XID 140`: Uncorrectable DBE or uncontained/unrecovered ECC error (cordon & drain node immediately).
  - `XID 74`: NVLink physical link / fabric error causing multi-GPU collective stalls.
  - `XID 79`: GPU fallen off the PCIe bus (hardware/PCIe slot failure).
  - `XID 119` / `XID 120`: GSP (GPU System Processor) RPC timeout or fatal internal firmware/hardware exception.
- **Silent Data Corruption (SDC) & Stragglers**: A degraded tensor core, thermal throttle, or flapping NVLink/RoCE lane produces `NaN`/`Inf` gradients or 2-3x slower step times without crashing, stalling the entire NCCL collective barrier.
- **Remediation Pipeline (`spot/straggler_detector.py`)**:
  1. `DCGM_FI_DEV_XID_ERRORS` alert triggers Node Problem Detector taint/cordon.
  2. **NCCL 2.24+ RAS Subsystem** (`localhost:28028` / `ncclras`) + `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` expose collective count disagreements across ranks before the 10-minute watchdog timeout hits.
  3. Periodic idle-node `dcgmi diag -r 3` and `nccl-tests` (`all_reduce_perf`) quarantine nodes falling >30% below fleet busbw median (`<70%`) or exceeding `1.25x` median step latency.

## 2. Model Supply-Chain Security & Guardrails

- **Format Mandate (`safetensors` vs `pickle`)**: PyTorch `.bin` / `.pt` files invoke Python's `pickle` module, enabling arbitrary code execution (`__reduce__`) at `torch.load()` time. `security/safetensors_validator.py` enforces SafeTensors headers (including `F4`, `F8_E4M3`, `F8_E8M0`, and `C64` dtypes) and rejects untrusted pickle/zip magic bytes and overlapping `data_offsets`.
- **Keyless Sigstore Signing (`model-signing` v1.0 & `cosign`)**: Every registered LoRA adapter and base snapshot pairs its SHA-256 manifest with **Sigstore (`model-signing` / `cosign`)** keyless OIDC certificates (Fulcio) and Rekor transparency log bundles (`verify_sigstore_bundle`), verified at admission time (`model_signing verify ... --identity ... --identity_provider ...`) so unsigned or tampered weights cannot mount into serving pods.
- **Unicode-Normalized Guardrails**: `security/ai-guardrails-middleware.py` applies NFKC normalization, strips zero-width/bidi-override characters, and detects/decodes **Unicode Tag smuggling (`U+E0000`–`U+E007F`)** ("ASCII smuggling") before evaluating prompt-injection and PII/secret redaction rules.
- **OTel GenAI & MCP Privacy Controls**: Standardized OpenTelemetry `gen_ai.*` and `mcp.*` traces (`gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `mcp.method.name`) keep `gen_ai.input.messages`, `gen_ai.output.messages`, and `gen_ai.system_instructions` opt-in (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false` by default) and scrub them in the OTel Collector.

## 3. 20% Cloud GPU Validation Sprint Budget (Hard Cap: $100-$150)

Run 80% of development locally in Kind/Docker, then execute focused, ephemeral cloud validation bursts:
- **Sprint A (Cluster + DCGM + DRA + NCCL)**: 1x `p4d.24xlarge` Spot (`~$9.88/hr`) or 4x A100 node for 2 hours (~`$20`), then `tofu destroy`.
- **Sprint B (vLLM V1 vs SGLang FP8 + KEDA)**: 1x `g5.12xlarge` or `L40S` / `H100` instance for 3 hours (~`$20-$30`) to collect real TTFT/TPOT/KEDA graphs.
- **Sprint C (KubeRay FSDP2 + Spot IMDSv2 Preemption)**: 2x Spot GPU nodes for 3 hours (~`$25`) to verify live checkpoint flush + resume on Spot termination.
