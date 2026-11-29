#!/usr/bin/env python3
"""Temporal-Style Deterministic Durable Agent Execution & Replay Engine.

Models event-sourced `WorkflowHistory`, deterministic step idempotency keys,
simulated mid-tool-chain Spot preemption/crashes, and exact history replay so
completed side-effecting tool calls (e.g. MCP deployments) execute once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class SimulatedPreemptionError(RuntimeError):
    """Raised when a simulated Spot preemption or pod crash interrupts execution."""


class NonDeterministicReplayError(RuntimeError):
    """Raised when a workflow definition diverges from its recorded WorkflowHistory."""


@dataclass(frozen=True)
class HistoryEvent:
    seq: int
    event_type: str
    step_id: str | None = None
    idempotency_key: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0


@dataclass(frozen=True)
class WorkflowStep:
    step_id: str
    name: str
    fn: Callable[[dict[str, Any]], dict[str, Any]]
    side_effecting: bool = False
    idempotency_key: str | None = None


@dataclass
class WorkflowHistory:
    workflow_id: str
    events: list[HistoryEvent] = field(default_factory=list)

    def append(
        self,
        event_type: str,
        *,
        step_id: str | None = None,
        idempotency_key: str | None = None,
        payload: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> HistoryEvent:
        event = HistoryEvent(
            seq=len(self.events) + 1,
            event_type=event_type,
            step_id=step_id,
            idempotency_key=idempotency_key,
            payload=dict(payload or {}),
            timestamp=round(time.time() if now is None else now, 6),
        )
        self.events.append(event)
        return event

    def completed_steps(self) -> dict[str, HistoryEvent]:
        """Return completed activity events keyed by deterministic idempotency key."""
        completed: dict[str, HistoryEvent] = {}
        for ev in self.events:
            if ev.event_type == "ACTIVITY_COMPLETED" and ev.idempotency_key:
                completed[ev.idempotency_key] = ev
        return completed

    def scheduled_steps(self) -> list[tuple[str, str]]:
        """Return ordered (step_id, idempotency_key) pairs recorded as scheduled."""
        scheduled: list[tuple[str, str]] = []
        for ev in self.events:
            if ev.event_type == "ACTIVITY_SCHEDULED" and ev.step_id and ev.idempotency_key:
                scheduled.append((ev.step_id, ev.idempotency_key))
        return scheduled

    def history_digest(self) -> str:
        """Compute deterministic SHA-256 digest over the workflow event sequence."""
        canonical = json.dumps(
            [
                {
                    "seq": ev.seq,
                    "event_type": ev.event_type,
                    "step_id": ev.step_id,
                    "idempotency_key": ev.idempotency_key,
                    "payload": ev.payload,
                }
                for ev in self.events
            ],
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "events": [asdict(ev) for ev in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowHistory:
        events = [
            HistoryEvent(
                seq=int(raw["seq"]),
                event_type=str(raw["event_type"]),
                step_id=raw.get("step_id"),
                idempotency_key=raw.get("idempotency_key"),
                payload=dict(raw.get("payload") or {}),
                timestamp=float(raw.get("timestamp", 0.0)),
            )
            for raw in data.get("events", [])
        ]
        return cls(workflow_id=str(data["workflow_id"]), events=events)

    def save(self, path: Path) -> None:
        """Atomically persist workflow history with fsync durability."""
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(self.to_dict(), indent=2, sort_keys=True).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def load(cls, path: Path) -> WorkflowHistory:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class DurableExecutionResult:
    workflow_id: str
    status: str
    executed_steps: list[str]
    replayed_steps: list[str]
    outputs: dict[str, Any]
    history: WorkflowHistory
    history_digest: str


def derive_step_idempotency_key(workflow_id: str, index: int, step: WorkflowStep) -> str:
    """Build deterministic step idempotency key used for replay and external MCP calls."""
    suffix = step.idempotency_key or f"{index}:{step.step_id}"
    return f"{workflow_id}:{suffix}"


class DurableAgentRunner:
    """Executes multi-step agent tool chains with deterministic event-sourced replay."""

    def __init__(self, history_dir: Path | None = None) -> None:
        self.history_dir = history_dir
        self._memory_store: dict[str, WorkflowHistory] = {}

    def _history_path(self, workflow_id: str) -> Path | None:
        if self.history_dir is None:
            return None
        safe_id = workflow_id.replace("/", "_")
        return self.history_dir / f"{safe_id}.history.json"

    def _load_or_create_history(self, workflow_id: str, context: dict[str, Any]) -> tuple[WorkflowHistory, bool]:
        path = self._history_path(workflow_id)
        if path is not None and path.exists():
            return WorkflowHistory.load(path), True
        if workflow_id in self._memory_store:
            return self._memory_store[workflow_id], True

        history = WorkflowHistory(workflow_id=workflow_id)
        history.append("WORKFLOW_STARTED", payload={"initial_keys": sorted(context.keys())})
        self._persist(history)
        return history, False

    def _persist(self, history: WorkflowHistory) -> None:
        self._memory_store[history.workflow_id] = history
        path = self._history_path(history.workflow_id)
        if path is not None:
            history.save(path)

    def get_history(self, workflow_id: str) -> WorkflowHistory | None:
        path = self._history_path(workflow_id)
        if path is not None and path.exists():
            return WorkflowHistory.load(path)
        return self._memory_store.get(workflow_id)

    def run(
        self,
        workflow_id: str,
        steps: list[WorkflowStep],
        initial_context: dict[str, Any] | None = None,
        *,
        crash_after_step: str | None = None,
        crash_before_step: str | None = None,
    ) -> DurableExecutionResult:
        if not steps:
            raise ValueError("steps must contain at least one WorkflowStep")

        context: dict[str, Any] = dict(initial_context or {})
        history, resumed = self._load_or_create_history(workflow_id, context)
        if resumed:
            history.append("WORKFLOW_RESUMED", payload={"attempt_event_count": len(history.events)})
            self._persist(history)

        completed = history.completed_steps()
        scheduled = history.scheduled_steps()
        executed_steps: list[str] = []
        replayed_steps: list[str] = []
        outputs: dict[str, Any] = {}

        for idx, step in enumerate(steps):
            idem_key = derive_step_idempotency_key(workflow_id, idx, step)

            if idx < len(scheduled):
                recorded_step_id, recorded_key = scheduled[idx]
                if (recorded_step_id, recorded_key) != (step.step_id, idem_key):
                    raise NonDeterministicReplayError(
                        f"Replay mismatch at index {idx}: recorded={(recorded_step_id, recorded_key)}, "
                        f"current={(step.step_id, idem_key)}"
                    )

            if idem_key in completed:
                cached_result = dict(completed[idem_key].payload.get("result") or {})
                outputs[step.step_id] = cached_result
                context.update(cached_result)
                replayed_steps.append(step.step_id)
                continue

            if crash_before_step == step.step_id:
                history.append(
                    "PREEMPTION_CHECKPOINTED",
                    step_id=step.step_id,
                    idempotency_key=idem_key,
                    payload={"reason": f"simulated_preemption_before:{step.step_id}"},
                )
                self._persist(history)
                raise SimulatedPreemptionError(f"Simulated pod preemption before step {step.step_id!r}")

            if idx >= len(scheduled):
                history.append(
                    "ACTIVITY_SCHEDULED",
                    step_id=step.step_id,
                    idempotency_key=idem_key,
                    payload={"name": step.name, "side_effecting": step.side_effecting},
                )
                self._persist(history)

            try:
                step_context = dict(context)
                step_context["idempotency_key"] = idem_key
                step_result = dict(step.fn(step_context) or {})
            except Exception as exc:
                history.append(
                    "ACTIVITY_FAILED",
                    step_id=step.step_id,
                    idempotency_key=idem_key,
                    payload={"error": str(exc)},
                )
                self._persist(history)
                raise

            history.append(
                "ACTIVITY_COMPLETED",
                step_id=step.step_id,
                idempotency_key=idem_key,
                payload={
                    "name": step.name,
                    "side_effecting": step.side_effecting,
                    "result": step_result,
                },
            )
            self._persist(history)
            outputs[step.step_id] = step_result
            context.update(step_result)
            executed_steps.append(step.step_id)

            if crash_after_step == step.step_id:
                history.append(
                    "PREEMPTION_CHECKPOINTED",
                    step_id=step.step_id,
                    idempotency_key=idem_key,
                    payload={"reason": f"simulated_preemption_after:{step.step_id}"},
                )
                self._persist(history)
                raise SimulatedPreemptionError(f"Simulated pod preemption after step {step.step_id!r}")

        history.append(
            "WORKFLOW_COMPLETED",
            payload={"executed_count": len(executed_steps), "replayed_count": len(replayed_steps)},
        )
        self._persist(history)
        return DurableExecutionResult(
            workflow_id=workflow_id,
            status="completed",
            executed_steps=executed_steps,
            replayed_steps=replayed_steps,
            outputs=outputs,
            history=history,
            history_digest=history.history_digest(),
        )


def run_preemption_demo(history_dir: Path | None = None) -> dict[str, Any]:
    """Demonstrate a mid-tool-chain Spot preemption and exactly-once MCP replay."""
    side_effect_counts = {"mcp_deploy_canary": 0, "mcp_promote_release": 0}

    def step_plan(ctx: dict[str, Any]) -> dict[str, Any]:
        return {"plan_id": f"plan-{ctx.get('release', 'v1')}", "target_replicas": 4}

    def step_deploy_canary(ctx: dict[str, Any]) -> dict[str, Any]:
        side_effect_counts["mcp_deploy_canary"] += 1
        return {
            "canary_deployment_id": f"dep-{ctx['plan_id']}",
            "deploy_idempotency_key": ctx["idempotency_key"],
        }

    def step_verify_eval(_ctx: dict[str, Any]) -> dict[str, Any]:
        return {"eval_passed": True, "faithfulness": 0.96}

    def step_promote_release(ctx: dict[str, Any]) -> dict[str, Any]:
        side_effect_counts["mcp_promote_release"] += 1
        return {"promoted_deployment_id": ctx["canary_deployment_id"], "traffic_pct": 100}

    steps = [
        WorkflowStep("plan_rollout", "Plan Canary Rollout", step_plan, side_effecting=False),
        WorkflowStep("mcp_deploy_canary", "MCP Deploy Canary", step_deploy_canary, side_effecting=True),
        WorkflowStep("verify_otel_eval", "Verify OTel Eval Gate", step_verify_eval, side_effecting=False),
        WorkflowStep("mcp_promote_release", "MCP Promote Release", step_promote_release, side_effecting=True),
    ]

    if history_dir is None:
        with tempfile.TemporaryDirectory(prefix="durable-agent-") as tmp_dir:
            return run_preemption_demo(history_dir=Path(tmp_dir))

    runner = DurableAgentRunner(history_dir=history_dir)
    preempted_error: str | None = None
    try:
        runner.run(
            "wf-agent-rollout-001",
            steps,
            initial_context={"release": "llama3-fp8-rc2"},
            crash_after_step="mcp_deploy_canary",
        )
    except SimulatedPreemptionError as exc:
        preempted_error = str(exc)

    resumed_runner = DurableAgentRunner(history_dir=history_dir)
    resumed = resumed_runner.run(
        "wf-agent-rollout-001",
        steps,
        initial_context={"release": "llama3-fp8-rc2"},
    )
    return {
        "preempted_error": preempted_error,
        "resumed_status": resumed.status,
        "replayed_steps": resumed.replayed_steps,
        "executed_steps": resumed.executed_steps,
        "side_effect_counts": side_effect_counts,
        "history_events": len(resumed.history.events),
        "history_digest": resumed.history_digest,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Durable Agent Workflow Replay Engine")
    parser.add_argument("--demo", action="store_true", help="Run Spot preemption & replay simulation")
    parser.add_argument("--history-dir", type=Path, default=None, help="Optional directory for JSON history")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = run_preemption_demo(history_dir=args.history_dir)
    print(json.dumps(summary, indent=2))
