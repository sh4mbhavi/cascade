"""Tests for cascade.ingest — Stage 1 media hashing (SHA-256 + pHash).

Covers:
- Hash format correctness (64-char hex SHA-256, p:-prefixed pHash)
- Determinism: same image bytes → same SHA-256
- Distinctness: different images → different SHA-256
- Audit log: exactly one ingest.begin and one ingest.complete entry
- Error path: missing input/media.png raises FileNotFoundError
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from cascade.ingest import run_ingest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_image(case_dir: Path, color: tuple[int, int, int] = (255, 0, 0)) -> Path:
    """Save a tiny 16×16 PIL image to case_dir/input/media.png and return its path."""
    input_dir = case_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    media = input_dir / "media.png"
    Image.new("RGB", (16, 16), color).save(str(media))
    return media


def _read_audit(audit_path: Path) -> list[dict]:  # type: ignore[type-arg]
    """Parse an audit.jsonl into a list of dicts."""
    return [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIngestHashFormat:
    """SHA-256 and pHash format checks."""

    def test_ingest_produces_sha256_and_phash(self, tmp_path: Path) -> None:
        """run_ingest must return a 64-char hex SHA-256 and a p:-prefixed pHash."""
        _make_image(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        result = run_ingest(tmp_path, "CASE-TEST-001", audit_path, seed=42)

        assert len(result["sha256"]) == 64
        assert all(c in "0123456789abcdef" for c in result["sha256"])
        assert result["phash"].startswith("p:")
        assert len(result["phash"]) > 2  # at least one hex char after the prefix

    def test_ingest_deterministic_hash(self, tmp_path: Path) -> None:
        """Same image bytes must produce the same SHA-256 on two independent runs."""
        _make_image(tmp_path)

        audit_a = tmp_path / "audit_a.jsonl"
        audit_b = tmp_path / "audit_b.jsonl"

        result_a = run_ingest(tmp_path, "CASE-DET-A", audit_a, seed=42)
        result_b = run_ingest(tmp_path, "CASE-DET-B", audit_b, seed=42)

        assert result_a["sha256"] == result_b["sha256"]

    def test_ingest_distinct_images_distinct_sha256(self, tmp_path: Path) -> None:
        """Different PIL images must produce different SHA-256 digests."""
        case_red = tmp_path / "red"
        case_blue = tmp_path / "blue"

        _make_image(case_red, color=(255, 0, 0))
        _make_image(case_blue, color=(0, 0, 255))

        result_red = run_ingest(case_red, "CASE-RED", case_red / "audit.jsonl", seed=0)
        result_blue = run_ingest(
            case_blue, "CASE-BLUE", case_blue / "audit.jsonl", seed=0
        )

        assert result_red["sha256"] != result_blue["sha256"]


class TestIngestAuditLog:
    """Audit log correctness for Stage 1."""

    def test_ingest_writes_audit_entries(self, tmp_path: Path) -> None:
        """run_ingest must write exactly one ingest.begin and one ingest.complete entry."""  # noqa: E501
        _make_image(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        result = run_ingest(tmp_path, "CASE-AUDIT-001", audit_path, seed=7)

        entries = _read_audit(audit_path)
        events = [e["event"] for e in entries]

        assert events.count("ingest.begin") == 1
        assert events.count("ingest.complete") == 1

        complete = next(e for e in entries if e["event"] == "ingest.complete")
        assert len(complete["outputs"]) == 1
        output = complete["outputs"][0]

        # sha256 in audit must match the returned digest
        assert output["sha256"] == result["sha256"]

        # phash must be present in the output record
        assert "phash" in output
        assert output["phash"] == result["phash"]

    def test_ingest_audit_entries_have_utc_timestamps(self, tmp_path: Path) -> None:
        """Every audit entry must carry an ISO 8601 UTC timestamp ending with Z."""
        _make_image(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        run_ingest(tmp_path, "CASE-TS-001", audit_path, seed=0)

        for entry in _read_audit(audit_path):
            assert "ts" in entry
            assert entry["ts"].endswith("Z")
            assert "T" in entry["ts"]


class TestIngestErrorPaths:
    """Error handling for Stage 1."""

    def test_ingest_missing_media_raises_filenotfound(self, tmp_path: Path) -> None:
        """run_ingest must raise FileNotFoundError when input/media.png is absent."""
        # Do NOT create input/media.png
        audit_path = tmp_path / "audit.jsonl"

        with pytest.raises(FileNotFoundError, match="Input media not found"):
            run_ingest(tmp_path, "CASE-MISSING", audit_path, seed=0)
