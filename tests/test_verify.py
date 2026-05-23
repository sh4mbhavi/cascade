"""Tests for cascade.verify — hash manifest verification.

Covers all four tamper scenarios required by FORENSICS.md §11:
pass, modified file, missing file, extra file.
"""

from __future__ import annotations

import json
from pathlib import Path

from cascade.audit import make_entry, write_entry
from cascade.manifest import build_manifest, write_manifest
from cascade.verify import run_verify


def _make_case(tmp_cases: Path, case_id: str) -> Path:
    """Create a minimal valid case folder with a manifest."""
    case_dir = tmp_cases / case_id
    case_dir.mkdir(parents=True)
    audit_path = case_dir / "audit.jsonl"
    write_entry(
        audit_path,
        make_entry(
            case_id=case_id,
            stage="session",
            event="session.start",
            operation="test session",
            inputs=[],
            outputs=[],
            seed=0,
        ),
    )
    artefacts = case_dir / "artefacts"
    artefacts.mkdir()
    (artefacts / "features.csv").write_text("case_id\nCASE-X\n", encoding="utf-8")
    manifest = build_manifest(case_id, case_dir)
    write_manifest(manifest, case_dir)
    return case_dir


class TestVerifyPass:
    """Tests for the happy path — unmodified case folder passes."""

    def test_clean_case_returns_0(self, tmp_path: Path) -> None:
        """An unmodified case must return exit code 0."""
        case_id = "CASE-CLEAN"
        _make_case(tmp_path, case_id)
        assert run_verify(case_id, cases_dir=tmp_path) == 0

    def test_multiple_files(self, tmp_path: Path) -> None:
        """A case with multiple files must still return 0 when unmodified."""
        case_id = "CASE-MULTI"
        case_dir = tmp_path / case_id
        case_dir.mkdir()
        for name in ("a.txt", "b.txt", "c.bin"):
            (case_dir / name).write_bytes(name.encode())
        write_manifest(build_manifest(case_id, case_dir), case_dir)
        assert run_verify(case_id, cases_dir=tmp_path) == 0


class TestVerifyModifiedFile:
    """Tests for tampered file detection."""

    def test_modified_file_detected(self, tmp_path: Path) -> None:
        """Overwriting a tracked file must return exit code 1."""
        case_id = "CASE-MOD"
        case_dir = _make_case(tmp_path, case_id)
        # Tamper: overwrite a tracked file
        (case_dir / "audit.jsonl").write_text(
            '{"event":"tampered"}\n', encoding="utf-8"
        )
        result = run_verify(case_id, cases_dir=tmp_path)
        assert result == 1

    def test_modified_artefact_detected(self, tmp_path: Path) -> None:
        """Overwriting an artefact must return exit code 1."""
        case_id = "CASE-MOD2"
        case_dir = _make_case(tmp_path, case_id)
        (case_dir / "artefacts" / "features.csv").write_text(
            "case_id\nTAMPERED\n", encoding="utf-8"
        )
        assert run_verify(case_id, cases_dir=tmp_path) == 1


class TestVerifyAuditChainHead:
    """Tests for the audit_chain_head cross-check between manifest and log."""

    def test_truncated_audit_log_fails(self, tmp_path: Path) -> None:
        """Removing the last audit entry after the manifest is sealed must fail."""
        case_id = "CASE-TRUNC"
        case_dir = _make_case(tmp_path, case_id)
        audit_path = case_dir / "audit.jsonl"
        lines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Drop the last entry so the chain head no longer matches the manifest
        audit_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        assert run_verify(case_id, cases_dir=tmp_path) == 1


class TestVerifyMissingFile:
    """Tests for missing file detection."""

    def test_missing_file_detected(self, tmp_path: Path) -> None:
        """Deleting a tracked file must return exit code 1."""
        case_id = "CASE-MISS"
        case_dir = _make_case(tmp_path, case_id)
        (case_dir / "audit.jsonl").unlink()
        assert run_verify(case_id, cases_dir=tmp_path) == 1


class TestVerifyExtraFile:
    """Tests for extra (unlisted) file detection."""

    def test_extra_file_flagged(self, tmp_path: Path) -> None:
        """A file added after the manifest was created must return exit code 1."""
        case_id = "CASE-EXTRA"
        case_dir = _make_case(tmp_path, case_id)
        # Add a file after the manifest was created
        (case_dir / "intruder.txt").write_text("not in manifest")
        assert run_verify(case_id, cases_dir=tmp_path) == 1


class TestVerifyMissingManifest:
    """Tests for missing manifest.json detection."""

    def test_no_manifest_returns_2(self, tmp_path: Path) -> None:
        """A case with no manifest.json must return exit code 2."""
        case_id = "CASE-NOMAN"
        case_dir = tmp_path / case_id
        case_dir.mkdir()
        (case_dir / "audit.jsonl").write_text("{}\n")
        # No manifest.json written
        assert run_verify(case_id, cases_dir=tmp_path) == 2


class TestVerifyInvalidManifest:
    """Tests for corrupt or schema-invalid manifest.json detection."""

    def test_corrupt_json_returns_3(self, tmp_path: Path) -> None:
        """A manifest with invalid JSON syntax must return exit code 3."""
        case_id = "CASE-CORRUPT"
        case_dir = tmp_path / case_id
        case_dir.mkdir()
        (case_dir / "manifest.json").write_text("not valid json{{{")
        result = run_verify(case_id, cases_dir=tmp_path)
        assert result == 3

    def test_missing_keys_returns_3(self, tmp_path: Path) -> None:
        """A manifest with missing required keys must return exit code 3."""
        case_id = "CASE-BADKEYS"
        case_dir = tmp_path / case_id
        case_dir.mkdir()
        (case_dir / "manifest.json").write_text(json.dumps({"case_id": "X"}))
        assert run_verify(case_id, cases_dir=tmp_path) == 3
