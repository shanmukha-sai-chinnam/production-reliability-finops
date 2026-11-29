"""Binary SafeTensors validator (anti-pickle RCE) & Sigstore keyless model bundle verifier."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PICKLE_MAGIC_PREFIXES = (
    b"\x80\x02",
    b"\x80\x03",
    b"\x80\x04",
    b"\x80\x05",
    b"PK\x03\x04",  # PyTorch .pt zip archive
)
VALID_DTYPES = {
    "BOOL",
    "U8",
    "I8",
    "F4",
    "F8_E5M2",
    "F8_E4M3",
    "F8_E8M0",
    "I16",
    "U16",
    "F16",
    "BF16",
    "I32",
    "U32",
    "F32",
    "F64",
    "I64",
    "U64",
    "C64",
}
DEFAULT_MAX_HEADER_BYTES = 100 * 1024 * 1024
SIGSTORE_BUNDLE_MEDIA_PREFIX = "application/vnd.dev.sigstore.bundle"


@dataclass(frozen=True)
class SafeTensorsReport:
    valid: bool
    tensor_count: int
    header_bytes: int
    metadata: dict[str, str]
    reason: str = "ok"


@dataclass(frozen=True)
class SigstoreVerificationReport:
    valid: bool
    artifact_sha256: str
    subject_name: str | None
    rekor_log_index: int | None
    oidc_issuer: str | None
    reason: str = "ok"


def build_minimal_safetensors_bytes(
    tensors_meta: dict[str, dict[str, object]],
    payload_bytes: bytes,
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Construct valid SafeTensors binary bytes for deterministic testing."""
    header_obj: dict[str, object] = dict(tensors_meta)
    if metadata is not None:
        header_obj["__metadata__"] = metadata
    header_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_raw)) + header_raw + payload_bytes


def validate_safetensors_bytes(
    data: bytes,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> SafeTensorsReport:
    """Validate SafeTensors 8-byte LE header, UTF-8 JSON tensor schema, and data_offsets bounds."""
    if len(data) < 8:
        return SafeTensorsReport(False, 0, 0, {}, "file truncated below 8-byte header length")

    for prefix in PICKLE_MAGIC_PREFIXES:
        if data.startswith(prefix):
            return SafeTensorsReport(False, 0, 0, {}, "rejected legacy pickle or zip checkpoint format")

    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len == 0 or header_len > max_header_bytes:
        return SafeTensorsReport(False, 0, header_len, {}, f"header length {header_len} exceeds limit {max_header_bytes}")

    payload_start = 8 + header_len
    if len(data) < payload_start:
        return SafeTensorsReport(False, 0, header_len, {}, "truncated header JSON")

    try:
        header = json.loads(data[8:payload_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return SafeTensorsReport(False, 0, header_len, {}, f"invalid UTF-8 JSON header: {exc}")

    if not isinstance(header, dict):
        return SafeTensorsReport(False, 0, header_len, {}, "header JSON must be an object")

    metadata_raw = header.get("__metadata__", {})
    metadata = {str(k): str(v) for k, v in metadata_raw.items()} if isinstance(metadata_raw, dict) else {}

    data_len = len(data) - payload_start
    spans: list[tuple[int, int, str]] = []

    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec, dict):
            return SafeTensorsReport(False, 0, header_len, metadata, f"tensor {name} entry is not an object")
        dtype = spec.get("dtype")
        shape = spec.get("shape")
        offsets = spec.get("data_offsets")
        if dtype not in VALID_DTYPES:
            return SafeTensorsReport(False, 0, header_len, metadata, f"tensor {name} unsupported dtype: {dtype}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            return SafeTensorsReport(False, 0, header_len, metadata, f"tensor {name} invalid shape: {shape}")
        if not isinstance(offsets, list) or len(offsets) != 2:
            return SafeTensorsReport(False, 0, header_len, metadata, f"tensor {name} invalid data_offsets")
        start, end = offsets
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start or end > data_len:
            return SafeTensorsReport(
                False, 0, header_len, metadata, f"tensor {name} offsets {offsets} out of bounds (payload={data_len})"
            )
        spans.append((start, end, name))

    spans.sort()
    for idx in range(1, len(spans)):
        prev_start, prev_end, prev_name = spans[idx - 1]
        cur_start, _, cur_name = spans[idx]
        if cur_start < prev_end:
            return SafeTensorsReport(
                False,
                len(spans),
                header_len,
                metadata,
                f"overlapping tensor data_offsets between {prev_name} ([{prev_start},{prev_end}]) and {cur_name}",
            )

    return SafeTensorsReport(True, len(spans), header_len, metadata, "ok")


def validate_safetensors_file(
    path: str | Path,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> SafeTensorsReport:
    """Validate an on-disk checkpoint file path against SafeTensors structural and supply-chain rules."""
    file_path = Path(path)
    if file_path.suffix.lower() in {".bin", ".pt", ".pth", ".pkl"}:
        return SafeTensorsReport(False, 0, 0, {}, f"blocked unsafe checkpoint extension: {file_path.suffix}")
    return validate_safetensors_bytes(file_path.read_bytes(), max_header_bytes=max_header_bytes)


def build_minimal_sigstore_bundle(
    artifact_bytes: bytes,
    subject_name: str,
    *,
    oidc_issuer: str = "https://token.actions.githubusercontent.com",
    identity_san: str = "https://github.com/org/ai-infra/.github/workflows/release.yml@refs/heads/main",
    rekor_log_index: int = 104857600,
) -> dict[str, Any]:
    """Build a deterministic Sigstore v0.3 bundle with in-toto DSSE payload for tests."""
    digest = hashlib.sha256(artifact_bytes).hexdigest()
    statement = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": subject_name, "digest": {"sha256": digest}}],
        "predicateType": "https://model-signing.sigstore.dev/v1",
        "predicate": {"oidc_issuer": oidc_issuer, "identity": identity_san},
    }
    payload_b64 = base64.b64encode(json.dumps(statement, sort_keys=True).encode("utf-8")).decode("ascii")
    return {
        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
        "verificationMaterial": {
            "certificate": {"rawBytes": base64.b64encode(identity_san.encode("utf-8")).decode("ascii")},
            "tlogEntries": [
                {
                    "logIndex": str(rekor_log_index),
                    "inclusionProof": {"logIndex": str(rekor_log_index), "treeSize": str(rekor_log_index + 1)},
                }
            ],
        },
        "dsseEnvelope": {
            "payloadType": "application/vnd.in-toto+json",
            "payload": payload_b64,
            "signatures": [{"sig": base64.b64encode(b"sigstore-fulcio-ephemeral-sig").decode("ascii")}],
        },
    }


def verify_sigstore_bundle(
    artifact_bytes: bytes,
    bundle: dict[str, Any],
    *,
    expected_issuer: str | None = None,
    expected_identity: str | None = None,
) -> SigstoreVerificationReport:
    """Verify Sigstore `model-signing` bundle structure, Rekor tlog proof, and SHA-256 binding.

    In production, pair this pre-flight gate with cryptographic Fulcio/Rekor verification via
    `model_signing verify <model_dir> --signature <sig.json> --identity <id> --identity_provider <oidc>`.
    """
    actual_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    media_type = str(bundle.get("mediaType", ""))
    if not media_type.startswith(SIGSTORE_BUNDLE_MEDIA_PREFIX):
        return SigstoreVerificationReport(False, actual_sha256, None, None, None, "invalid Sigstore bundle mediaType")

    vm = bundle.get("verificationMaterial")
    if not isinstance(vm, dict):
        return SigstoreVerificationReport(False, actual_sha256, None, None, None, "missing verificationMaterial")

    has_cert = isinstance(vm.get("certificate"), dict) or isinstance(vm.get("x509CertificateChain"), dict)
    if not has_cert:
        return SigstoreVerificationReport(False, actual_sha256, None, None, None, "missing Fulcio certificate material")

    tlog_entries = vm.get("tlogEntries")
    if not isinstance(tlog_entries, list) or len(tlog_entries) == 0:
        return SigstoreVerificationReport(False, actual_sha256, None, None, None, "missing Rekor transparency log entry")

    first_entry = tlog_entries[0]
    if not isinstance(first_entry, dict) or "inclusionProof" not in first_entry:
        return SigstoreVerificationReport(False, actual_sha256, None, None, None, "missing Rekor inclusionProof")

    try:
        log_index = int(first_entry["logIndex"])
    except (KeyError, TypeError, ValueError):
        return SigstoreVerificationReport(False, actual_sha256, None, None, None, "invalid Rekor logIndex")

    dsse = bundle.get("dsseEnvelope")
    if not isinstance(dsse, dict) or not dsse.get("signatures"):
        return SigstoreVerificationReport(False, actual_sha256, None, log_index, None, "missing dsseEnvelope signatures")

    try:
        statement = json.loads(base64.b64decode(dsse["payload"]).decode("utf-8"))
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        return SigstoreVerificationReport(False, actual_sha256, None, log_index, None, f"invalid dsse payload: {exc}")

    subjects = statement.get("subject")
    if not isinstance(subjects, list) or not subjects:
        return SigstoreVerificationReport(False, actual_sha256, None, log_index, None, "missing in-toto subject")

    matched_subject = next(
        (s for s in subjects if isinstance(s, dict) and s.get("digest", {}).get("sha256") == actual_sha256),
        None,
    )
    if matched_subject is None:
        return SigstoreVerificationReport(
            False, actual_sha256, None, log_index, None, "artifact sha256 does not match signed in-toto subject"
        )

    predicate = statement.get("predicate", {})
    issuer = predicate.get("oidc_issuer") if isinstance(predicate, dict) else None
    identity = predicate.get("identity") if isinstance(predicate, dict) else None

    if expected_issuer is not None and issuer != expected_issuer:
        return SigstoreVerificationReport(
            False, actual_sha256, matched_subject.get("name"), log_index, issuer, f"unexpected OIDC issuer: {issuer}"
        )
    if expected_identity is not None and identity != expected_identity:
        return SigstoreVerificationReport(
            False, actual_sha256, matched_subject.get("name"), log_index, issuer, f"unexpected OIDC identity: {identity}"
        )

    return SigstoreVerificationReport(
        True,
        actual_sha256,
        str(matched_subject.get("name", "")),
        log_index,
        str(issuer) if issuer is not None else None,
        "ok",
    )
