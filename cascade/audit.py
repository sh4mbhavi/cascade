"""Append-only JSONL audit log writer with schema validation.

Every pipeline stage writes structured events here. The file is never edited,
only appended. Schema validation runs before each write; a failed validation
is a fatal error (not silently swallowed).
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Required, TypedDict, cast

from cascade.config import VERSION

GENESIS_HASH: str = "0" * 64


class AuditOutput(TypedDict, total=False):
    """Output file reference in an audit entry."""

    path: Required[str]
    sha256: Required[str]
    phash: str  # only present for ingest entries
    # Phase 2 optional fields
    feature_values: dict[str, float]
    sentinel_triggered: dict[str, bool]
    temporal_completeness: bool
    probability_synthetic: float
    confidence_interval_95: tuple[float, float]
    top_feature_importances: dict[str, float]
    model_version: str
    calibration_method: str


class AuditEntry(TypedDict):
    """Schema for a single audit log event."""

    ts: str
    case_id: str
    stage: str
    event: str
    operation: str
    inputs: list[str]
    outputs: list[AuditOutput]
    tool_version: str
    seed: int


_REQUIRED_FIELDS: frozenset[str] = frozenset(AuditEntry.__required_keys__)

VALID_STAGES: frozenset[str] = frozenset(
    {"session", "ingest", "graph", "features", "score", "report", "manifest"}
)


def canonical_serialise(entry: dict[str, Any]) -> str:
    """Return a deterministic JSON string suitable for hashing.

    Keys are sorted at every level; ``entry_hash`` is excluded to prevent a
    circular dependency when computing the hash of the entry itself.
    """
    filtered = {k: v for k, v in entry.items() if k != "entry_hash"}
    return json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_entry_hash(entry: dict[str, Any]) -> str:
    """SHA-256 of the canonical serialisation of *entry* (excluding ``entry_hash``)."""
    return hashlib.sha256(canonical_serialise(entry).encode("utf-8")).hexdigest()


def read_chain_head(audit_path: Path) -> str:
    """Return the ``entry_hash`` of the last JSONL line, or ``GENESIS_HASH`` if absent.

    This is the canonical chain-head value: the hash of the final audit entry
    at the moment the log was sealed.  The manifest records it so that
    truncation or post-seal rebuilds can be detected during verification.
    """
    if not audit_path.exists():
        return GENESIS_HASH
    lines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return GENESIS_HASH
    last = json.loads(lines[-1])
    return last.get("entry_hash", GENESIS_HASH)


def verify_audit_chain(audit_path: Path) -> int | None:
    """Walk the audit log hash chain from genesis.

    For each entry the function recomputes its hash and checks that
    ``prev_hash`` equals the hash of the immediately preceding entry
    (genesis for the first entry).

    Returns:
        ``None`` if the chain is intact, or the 0-based index of the
        first entry where the chain breaks.
    """
    if not audit_path.exists():
        return None
    lines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    expected_prev = GENESIS_HASH
    for i, line in enumerate(lines):
        entry: dict[str, Any] = json.loads(line)
        if entry.get("prev_hash") != expected_prev:
            return i
        recomputed = compute_entry_hash(entry)
        if entry.get("entry_hash") != recomputed:
            return i
        expected_prev = recomputed
    return None


def now_utc() -> str:
    """Return the current UTC time as an ISO 8601 string with Z suffix."""
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def validate_entry(entry: dict[str, Any]) -> None:
    """Validate an audit entry against the required schema.

    Args:
        entry: Candidate audit entry dict.

    Raises:
        ValueError: If required fields are missing or a field has a wrong type.
        TypeError: If ``inputs`` or ``outputs`` are not lists.
    """
    missing = _REQUIRED_FIELDS - set(entry.keys())
    if missing:
        raise ValueError(f"Audit entry missing required fields: {sorted(missing)}")
    if not isinstance(entry["inputs"], list):
        raise TypeError("Audit entry 'inputs' must be a list")
    if not isinstance(entry["outputs"], list):
        raise TypeError("Audit entry 'outputs' must be a list")
    if not isinstance(entry["seed"], int):
        raise TypeError("Audit entry 'seed' must be an int")
    for output in entry["outputs"]:
        if "path" not in output or "sha256" not in output:
            raise ValueError("Each output must have 'path' and 'sha256' keys")


def write_entry(audit_path: Path, entry: AuditEntry) -> None:
    """Append a validated entry to the audit log.

    Always opens the file in append mode. Never truncates or overwrites.

    Args:
        audit_path: Path to the ``audit.jsonl`` file.
        entry: Audit entry dict; validated before writing.

    Raises:
        ValueError: If the entry fails schema validation.
    """
    # cast() narrows the type to AuditEntry for downstream consumers and
    # type-check-time callers. The runtime contract is enforced by
    # validate_entry() above; the cast does not bypass validation. If a
    # malformed dict reaches write_entry directly (bypassing make_entry),
    # validate_entry raises before the file write happens.
    validate_entry(cast(dict[str, Any], entry))
    enriched: dict[str, Any] = dict(entry)
    enriched["prev_hash"] = read_chain_head(audit_path)
    enriched["entry_hash"] = compute_entry_hash(enriched)
    with open(audit_path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(enriched, separators=(",", ":")) + "\n")


def make_entry(
    case_id: str,
    stage: str,
    event: str,
    operation: str,
    inputs: list[str],
    outputs: list[AuditOutput],
    seed: int,
) -> AuditEntry:
    """Construct a validated audit entry with the current UTC timestamp.

    Args:
        case_id: Case identifier string.
        stage: Pipeline stage name (e.g. ``"ingest"``).
        event: Event name (e.g. ``"ingest.complete"``).
        operation: Human-readable description of what was done.
        inputs: List of relative input file paths.
        outputs: List of output file references (path + sha256, optionally phash).
        seed: Random seed in use for this run.

    Returns:
        A fully populated :class:`AuditEntry`.
    """
    return AuditEntry(
        ts=now_utc(),
        case_id=case_id,
        stage=stage,
        event=event,
        operation=operation,
        inputs=inputs,
        outputs=outputs,
        tool_version=VERSION,
        seed=seed,
    )
