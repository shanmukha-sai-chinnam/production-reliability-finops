#!/usr/bin/env python3
"""OpenTelemetry GenAI, Agent & MCP Semantic Conventions + Langfuse Trace Builder."""

from __future__ import annotations

import os
import uuid
from dataclasses import asdict, dataclass

OTEL_CAPTURE_CONTENT_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
DEFAULT_MCP_PROTOCOL_VERSION = "2025-11-25"


@dataclass(frozen=True)
class LLMTraceSpan:
    trace_id: str
    span_id: str
    model: str
    tenant_id: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    cache_hit: bool
    estimated_cost_usd: float
    provider: str = "vllm"
    operation: str = "chat"
    cached_tokens: int = 0


@dataclass(frozen=True)
class AgentTraceSpan:
    trace_id: str
    span_id: str
    agent_name: str
    agent_id: str
    tenant_id: str
    agent_version: str = "1.0.0"
    operation: str = "invoke_agent"
    provider: str = "langgraph"


@dataclass(frozen=True)
class McpToolSpan:
    trace_id: str
    span_id: str
    tool_name: str
    tenant_id: str
    mcp_method: str = "tools/call"
    protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION
    session_id: str = ""
    resource_uri: str | None = None
    operation: str = "execute_tool"


def resolve_capture_content(explicit: bool | None = None) -> bool:
    """Resolve opt-in GenAI message capture setting (disabled by default for privacy)."""
    if explicit is not None:
        return explicit
    return os.getenv(OTEL_CAPTURE_CONTENT_ENV, "false").strip().lower() in {"1", "true", "yes"}


def format_span_name(operation: str, target: str) -> str:
    """Return low-cardinality OTel GenAI span name `{operation} {target}`."""
    return f"{operation} {target}".strip()


def build_llm_span(
    model: str,
    tenant_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    ttft_ms: float,
    tpot_ms: float,
    cache_hit: bool = False,
    prompt_cost_per_1m: float = 0.08,
    completion_cost_per_1m: float = 0.35,
    provider: str = "vllm",
    operation: str = "chat",
    cached_tokens: int | None = None,
) -> LLMTraceSpan:
    effective_cached = prompt_tokens if (cache_hit and cached_tokens is None) else (cached_tokens or 0)
    if cache_hit:
        cost_usd = 0.0
    else:
        billable_prompt = max(0, prompt_tokens - effective_cached)
        cost_usd = (
            (billable_prompt * prompt_cost_per_1m) + (completion_tokens * completion_cost_per_1m)
        ) / 1_000_000.0

    return LLMTraceSpan(
        trace_id=uuid.uuid4().hex,
        span_id=uuid.uuid4().hex[:16],
        model=model,
        tenant_id=tenant_id,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2),
        cache_hit=cache_hit,
        estimated_cost_usd=round(cost_usd, 8),
        provider=provider,
        operation=operation,
        cached_tokens=effective_cached,
    )


def build_agent_span(
    agent_name: str,
    agent_id: str,
    tenant_id: str,
    *,
    agent_version: str = "1.0.0",
    provider: str = "langgraph",
    operation: str = "invoke_agent",
    trace_id: str | None = None,
) -> AgentTraceSpan:
    return AgentTraceSpan(
        trace_id=trace_id or uuid.uuid4().hex,
        span_id=uuid.uuid4().hex[:16],
        agent_name=agent_name,
        agent_id=agent_id,
        tenant_id=tenant_id,
        agent_version=agent_version,
        operation=operation,
        provider=provider,
    )


def build_mcp_tool_span(
    tool_name: str,
    tenant_id: str,
    *,
    mcp_method: str = "tools/call",
    protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION,
    session_id: str | None = None,
    resource_uri: str | None = None,
    trace_id: str | None = None,
) -> McpToolSpan:
    return McpToolSpan(
        trace_id=trace_id or uuid.uuid4().hex,
        span_id=uuid.uuid4().hex[:16],
        tool_name=tool_name,
        tenant_id=tenant_id,
        mcp_method=mcp_method,
        protocol_version=protocol_version,
        session_id=session_id or uuid.uuid4().hex[:12],
        resource_uri=resource_uri,
    )


def build_mcp_meta_carrier(trace_id: str, span_id: str, sampled: bool = True) -> dict[str, str]:
    """Build W3C Trace Context `_meta` carrier for MCP JSON-RPC `params._meta` propagation."""
    flags = "01" if sampled else "00"
    return {"traceparent": f"00-{trace_id}-{span_id}-{flags}"}


def to_otlp_attributes(
    span: LLMTraceSpan | AgentTraceSpan | McpToolSpan,
    *,
    capture_content: bool = False,
    input_messages: str | None = None,
    output_messages: str | None = None,
    system_instructions: str | None = None,
) -> dict[str, object]:
    """Map span fields onto official OpenTelemetry `gen_ai.*` & `mcp.*` semantic conventions."""
    if isinstance(span, AgentTraceSpan):
        attrs: dict[str, object] = {
            "gen_ai.operation.name": span.operation,
            "gen_ai.provider.name": span.provider,
            "gen_ai.agent.name": span.agent_name,
            "gen_ai.agent.id": span.agent_id,
            "gen_ai.agent.version": span.agent_version,
            "gen_ai.tenant_id": span.tenant_id,
            "otel.span.name": format_span_name(span.operation, span.agent_name),
        }
        return attrs

    if isinstance(span, McpToolSpan):
        attrs = {
            "gen_ai.operation.name": span.operation,
            "gen_ai.tool.name": span.tool_name,
            "gen_ai.tenant_id": span.tenant_id,
            "mcp.method.name": span.mcp_method,
            "mcp.protocol.version": span.protocol_version,
            "mcp.session.id": span.session_id,
            "otel.span.name": format_span_name(span.mcp_method, span.tool_name),
        }
        if span.resource_uri is not None:
            attrs["mcp.resource.uri"] = span.resource_uri
        return attrs

    data = asdict(span)
    attrs = {f"gen_ai.{k}": v for k, v in data.items()}
    attrs.update(
        {
            "gen_ai.operation.name": span.operation,
            "gen_ai.provider.name": span.provider,
            "gen_ai.request.model": span.model,
            "gen_ai.response.model": span.model,
            "gen_ai.usage.input_tokens": span.prompt_tokens,
            "gen_ai.usage.output_tokens": span.completion_tokens,
            "gen_ai.usage.cache_read.input_tokens": span.cached_tokens,
            "gen_ai.latency.ttft_ms": span.ttft_ms,
            "gen_ai.latency.tpot_ms": span.tpot_ms,
            "otel.span.name": format_span_name(span.operation, span.model),
        }
    )
    if capture_content and input_messages is not None:
        attrs["gen_ai.input.messages"] = input_messages
    if capture_content and output_messages is not None:
        attrs["gen_ai.output.messages"] = output_messages
    if capture_content and system_instructions is not None:
        attrs["gen_ai.system_instructions"] = system_instructions
    return attrs
