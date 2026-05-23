"""Tests for cascade.audit — append-only JSONL writer and schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cascade.audit import make_entry, validate_entry, verify_audit_chain, write_entry
from cascade.config import VERSION


def _minimal_entry(case_id: str = "CASE-TEST", seed: int = 42) -> dict:  # type: ignore[type-arg]
    return make_entry(
        case_id=case_id,
        stage="ingest",
        event="ingest.begin",
        operation="test operation",
        inputs=[],
        outputs=[],
        seed=seed,
    )


class TestValidateEntry:
    """Tests for the validate_entry schema checker."""

    def test_valid_minimal_entry_passes(self) -> None:
        """Valid minimal entry must not raise."""
        validate_entry(_minimal_entry())  # must not raise

    def test_missing_required_field_raises(self) -> None:
        """Missing a required field must raise ValueError."""
        entry = _minimal_entry()
        del entry["ts"]
        with pytest.raises(ValueError, match="missing required fields"):
            validate_entry(entry)

    def test_inputs_not_list_raises(self) -> None:
        """Non-list inputs must raise TypeError."""
        entry = _minimal_entry()
        entry["inputs"] = "not-a-list"
        with pytest.raises(TypeError, match="inputs"):
            validate_entry(entry)

    def test_outputs_not_list_raises(self) -> None:
        """Non-list outputs must raise TypeError."""
        entry = _minimal_entry()
        entry["outputs"] = "not-a-list"
        with pytest.raises(TypeError, match="outputs"):
            validate_entry(entry)

    def test_output_missing_sha256_raises(self) -> None:
        """Output entry missing sha256 key must raise ValueError."""
        entry = _minimal_entry()
        entry["outputs"] = [{"path": "a.txt"}]  # missing sha256
        with pytest.raises(ValueError, match="sha256"):
            validate_entry(entry)

    def test_seed_not_int_raises(self) -> None:
        """Non-integer seed must raise TypeError."""
        entry = _minimal_entry()
        entry["seed"] = "not-an-int"
        with pytest.raises(TypeError, match="seed"):
            validate_entry(entry)


class TestWriteEntry:
    """Tests for the write_entry append-only writer."""

    def test_creates_file_on_first_write(self, tmp_path: Path) -> None:
        """Writing to a non-existent path must create the file."""
        audit_path = tmp_path / "audit.jsonl"
        assert not audit_path.exists()
        write_entry(audit_path, _minimal_entry())
        assert audit_path.exists()

    def test_appends_not_overwrites(self, tmp_path: Path) -> None:
        """Writing two entries must produce two JSONL lines, not one."""
        audit_path = tmp_path / "audit.jsonl"
        write_entry(audit_path, _minimal_entry(case_id="CASE-A"))
        write_entry(audit_path, _minimal_entry(case_id="CASE-B"))
        lines = audit_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["case_id"] == "CASE-A"
        assert json.loads(lines[1])["case_id"] == "CASE-B"

    def test_written_entry_is_valid_json(self, tmp_path: Path) -> None:
        """Each written line must be valid JSON with expected fields."""
        audit_path = tmp_path / "audit.jsonl"
        write_entry(audit_path, _minimal_entry())
        line = audit_path.read_text(encoding="utf-8").strip()
        parsed = json.loads(line)
        assert parsed["stage"] == "ingest"
        assert parsed["tool_version"] == VERSION

    def test_append_only_after_existing_content(self, tmp_path: Path) -> None:
        """Writing a second entry never erases the first."""
        audit_path = tmp_path / "audit.jsonl"
        first = _minimal_entry()
        first["event"] = "session.start"
        write_entry(audit_path, first)
        original_first_line = audit_path.read_text(encoding="utf-8").splitlines()[0]

        second = _minimal_entry()
        second["event"] = "session.end"
        write_entry(audit_path, second)

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == original_first_line  # first line unchanged


class TestAuditChain:
    """Tests for hash-chain integrity in the audit log."""

    def test_intact_chain_passes(self, tmp_path: Path) -> None:
        """A chain written without any tampering must verify as intact (None)."""
        audit_path = tmp_path / "audit.jsonl"
        for i in range(5):
            write_entry(audit_path, _minimal_entry(case_id=f"CASE-{i}"))
        assert verify_audit_chain(audit_path) is None

    def test_mutated_middle_entry_fails_at_correct_index(self, tmp_path: Path) -> None:
        """Mutating entry 2 must cause verification to fail at index 2."""
        audit_path = tmp_path / "audit.jsonl"
        for i in range(5):
            write_entry(audit_path, _minimal_entry(case_id=f"CASE-{i}"))

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        tampered = json.loads(lines[2])
        tampered["operation"] = "TAMPERED"
        lines[2] = json.dumps(tampered)
        audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        assert verify_audit_chain(audit_path) == 2


class TestMakeEntry:
    """Tests for the make_entry factory function."""

    def test_tool_version_set_to_current(self) -> None:
        """Entry tool_version must match the package VERSION constant."""
        entry = make_entry(
            case_id="X",
            stage="ingest",
            event="ingest.begin",
            operation="op",
            inputs=[],
            outputs=[],
            seed=0,
        )
        assert entry["tool_version"] == VERSION

    def test_ts_is_utc_iso8601(self) -> None:
        """Entry timestamp must end with Z and contain a T separator."""
        entry = _minimal_entry()
        ts: str = entry["ts"]
        assert ts.endswith("Z")
        assert "T" in ts

    def test_required_events_pass_schema(self) -> None:
        """All 13 required pipeline events must produce schema-valid entries."""
        required_events = [
            ("session", "session.start"),
            ("ingest", "ingest.begin"),
            ("ingest", "ingest.complete"),
            ("graph", "graph.begin"),
            ("graph", "graph.complete"),
            ("features", "features.begin"),
            ("features", "features.complete"),
            ("score", "score.begin"),
            ("score", "score.complete"),
            ("report", "report.begin"),
            ("report", "report.complete"),
            ("manifest", "manifest.write"),
            ("session", "session.end"),
        ]
        for stage, event in required_events:
            entry = make_entry(
                case_id="CASE-TEST",
                stage=stage,
                event=event,
                operation="test",
                inputs=[],
                outputs=[],
                seed=42,
            )
            validate_entry(entry)  # must not raise
