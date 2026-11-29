#!/usr/bin/env python3
"""Spot GPU Fault-Tolerant Async Checkpointer, IMDSv2 Poller & SIGTERM Handler.

Decouples checkpoint encoding/checksum verification (`CheckpointCodec`) from
non-blocking worker flushing, corrupt-checkpoint fallback (`AsyncCheckpointManager`),
and EC2 IMDSv2 120s Spot interruption notice detection (`ImdsSpotMonitor`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

IMDS_TOKEN_URL = "http://169.254.169.254/latest/api/token"
IMDS_SPOT_ACTION_URL = "http://169.254.169.254/latest/meta-data/spot/instance-action"
IMDS_REBALANCE_URL = "http://169.254.169.254/latest/meta-data/events/recommendations/rebalance"


@dataclass(frozen=True)
class CheckpointMetadata:
    step: int
    epoch: int
    loss: float
    path: str
    sha256: str
    reason: str
    timestamp: float


@dataclass(frozen=True)
class SpotInterruptionNotice:
    action: str
    time: str
    source: str


def young_daly_checkpoint_interval(save_time_sec: float, mtbi_sec: float) -> float:
    """Compute optimal checkpoint cadence T_ckpt = sqrt(2 * T_save * MTBI) in seconds."""
    if save_time_sec <= 0.0 or mtbi_sec <= 0.0:
        raise ValueError("save_time_sec and mtbi_sec must be positive")
    return round(math.sqrt(2.0 * save_time_sec * mtbi_sec), 2)


class CheckpointCodec(Protocol):
    def encode(self, payload: dict[str, Any]) -> tuple[bytes, str]: ...
    def decode_verified(self, raw: bytes, expected_sha256: str) -> dict[str, Any]: ...


class JsonSha256Codec:
    """Deterministic canonical JSON serializer paired with SHA-256 verification."""

    def encode(self, payload: dict[str, Any]) -> tuple[bytes, str]:
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return raw, hashlib.sha256(raw).hexdigest()

    def decode_verified(self, raw: bytes, expected_sha256: str) -> dict[str, Any]:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"Checkpoint checksum mismatch: expected {expected_sha256}, got {actual}")
        return json.loads(raw.decode("utf-8"))


def _default_imds_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    timeout: float = 1.0,
) -> tuple[int, str]:
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""


class ImdsSpotMonitor:
    """Polls EC2 IMDSv2 for 120s Spot interruption or rebalance notices."""

    def __init__(
        self,
        preemption_event: threading.Event,
        requester: Callable[[str, str, dict[str, str] | None, float], tuple[int, str]] | None = None,
        token_ttl_sec: int = 21600,
        detect_rebalance: bool = False,
    ) -> None:
        self.preemption_event = preemption_event
        self._request = requester or _default_imds_request
        self.token_ttl_sec = token_ttl_sec
        self.detect_rebalance = detect_rebalance
        self.last_notice: SpotInterruptionNotice | None = None

    def _fetch_imdsv2_token(self) -> str:
        status, body = self._request(
            IMDS_TOKEN_URL,
            "PUT",
            {"X-aws-ec2-metadata-token-ttl-seconds": str(self.token_ttl_sec)},
            1.0,
        )
        if status != 200 or not body:
            raise RuntimeError(f"Failed to acquire IMDSv2 session token (status={status})")
        return body.strip()

    def poll_once(self) -> SpotInterruptionNotice | None:
        """Query IMDSv2 spot/instance-action (and optional rebalance) using session token."""
        token = self._fetch_imdsv2_token()
        headers = {"X-aws-ec2-metadata-token": token}

        status, body = self._request(IMDS_SPOT_ACTION_URL, "GET", headers, 1.0)
        if status == 200 and body:
            data = json.loads(body)
            notice = SpotInterruptionNotice(
                action=str(data.get("action", "terminate")),
                time=str(data.get("time", "")),
                source="imds_spot_action",
            )
            self.last_notice = notice
            self.preemption_event.set()
            return notice

        if self.detect_rebalance:
            r_status, r_body = self._request(IMDS_REBALANCE_URL, "GET", headers, 1.0)
            if r_status == 200 and r_body:
                r_data = json.loads(r_body)
                notice = SpotInterruptionNotice(
                    action="rebalance",
                    time=str(r_data.get("noticeTime", "")),
                    source="imds_rebalance",
                )
                self.last_notice = notice
                self.preemption_event.set()
                return notice

        return None


class AsyncCheckpointManager:
    def __init__(
        self,
        checkpoint_dir: Path,
        codec: CheckpointCodec | None = None,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.codec = codec or JsonSha256Codec()
        self.latest_pointer = self.checkpoint_dir / "LATEST.json"
        self.preemption_event = threading.Event()
        self._lock = threading.Lock()
        self._inflight: threading.Thread | None = None
        self.last_error: BaseException | None = None

    def install_sigterm_handler(self) -> None:
        def _on_signal(signum: int, _frame: Any) -> None:
            print(f"[spot-ckpt] Received signal {signum}; scheduling emergency checkpoint flush.")
            self.preemption_event.set()

        signal.signal(signal.SIGTERM, _on_signal)

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)

    def _write_checkpoint_sync(
        self,
        step: int,
        epoch: int,
        loss: float,
        weights: dict[str, list[float]],
        reason: str,
        extra_state: dict[str, Any] | None = None,
    ) -> CheckpointMetadata:
        ckpt_file = self.checkpoint_dir / f"ckpt-step-{step:06d}.json"
        payload: dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "loss": loss,
            "reason": reason,
            "weights": weights,
        }
        if extra_state is not None:
            payload["extra_state"] = extra_state

        raw, digest = self.codec.encode(payload)
        self._atomic_write(ckpt_file, raw)

        meta = CheckpointMetadata(
            step=step,
            epoch=epoch,
            loss=loss,
            path=str(ckpt_file),
            sha256=digest,
            reason=reason,
            timestamp=time.time(),
        )
        meta_bytes = (json.dumps(meta.__dict__, indent=2) + "\n").encode("utf-8")
        self._atomic_write(ckpt_file.with_suffix(".meta.json"), meta_bytes)
        self._atomic_write(self.latest_pointer, meta_bytes)
        return meta

    def _run_write(
        self,
        step: int,
        epoch: int,
        loss: float,
        weights: dict[str, list[float]],
        reason: str,
        extra_state: dict[str, Any] | None,
    ) -> None:
        try:
            self._write_checkpoint_sync(step, epoch, loss, weights, reason, extra_state)
        except BaseException as exc:  # noqa: BLE001
            self.last_error = exc

    def save_async(
        self,
        step: int,
        epoch: int,
        loss: float,
        weights: dict[str, list[float]],
        reason: str = "periodic",
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if self._inflight and self._inflight.is_alive():
                self._inflight.join()
            self.last_error = None
            self._inflight = threading.Thread(
                target=self._run_write,
                args=(step, epoch, loss, weights, reason, extra_state),
                daemon=False,
            )
            self._inflight.start()

    def emergency_flush(
        self,
        step: int,
        epoch: int,
        loss: float,
        weights: dict[str, list[float]],
        extra_state: dict[str, Any] | None = None,
    ) -> CheckpointMetadata:
        self.wait_for_flush()
        return self._write_checkpoint_sync(
            step, epoch, loss, weights, reason="spot_preemption_emergency", extra_state=extra_state
        )

    def wait_for_flush(self) -> None:
        with self._lock:
            if self._inflight and self._inflight.is_alive():
                self._inflight.join()
        if self.last_error is not None:
            raise RuntimeError(f"Async checkpoint flush failed: {self.last_error}") from self.last_error

    def _load_from_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        return self.codec.decode_verified(Path(meta["path"]).read_bytes(), meta["sha256"])

    def load_latest(self, fallback_on_corrupt: bool = False) -> dict[str, Any] | None:
        self.wait_for_flush()
        if self.latest_pointer.exists():
            try:
                return self._load_from_meta(json.loads(self.latest_pointer.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                if not fallback_on_corrupt:
                    raise

        if not fallback_on_corrupt:
            return None

        for sidecar in sorted(self.checkpoint_dir.glob("ckpt-step-*.meta.json"), reverse=True):
            try:
                return self._load_from_meta(json.loads(sidecar.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
        return None
