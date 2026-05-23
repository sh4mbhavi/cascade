"""End-to-end pipeline tests: full run + verify + tamper detection.

These tests exercise the full cascade pipeline (stages 1–5 + manifest)
and the verify subcommand.  They confirm:

1. A clean run passes verification.
2. Modifying an artefact is detected by verify (exit 1 + error report).
3. Removing a tracked file is detected by verify.
4. Adding an extra file is detected by verify.
5. The master hash embedded in the PDF matches manifest.json.

Note: these tests run the full pipeline on a tmp_path case directory, NOT
the real cases/ directory.  The pipeline helpers (run_ingest, run_graph, etc.)
are called directly with case_dir pointing to tmp_path.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

# ---------------------------------------------------------------------------
# Pipeline runner (shared with test_reproducibility.py)
# ---------------------------------------------------------------------------


def _make_minimal_png() -> bytes:
    """Return a valid 1×1 white RGB PNG."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        length = struct.pack(">I", len(data))
        crc = struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return length + tag + data + crc

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    iend = chunk(b"IEND", b"")
    return signature + ihdr + idat + iend


def _make_propagation_json() -> str:
    """Return a minimal deterministic propagation.json."""
    data = {
        "post_id": "e2e001",
        "author": "e2e_user",
        "subreddit": "deepfaketest",
        "created_utc": "2026-03-15T08:00:00Z",
        "title": "E2E test post for CASCADE verification",
        "body": "",
        "temporal_completeness": True,
        "crossposts": [],
        "comments": [],
        "account": {
            "created_utc": "2025-06-01T00:00:00Z",
            "karma_at_post": 750,
        },
        "co_engagement_graph": {"nodes": [], "edges": []},
    }
    return json.dumps(data, sort_keys=True, indent=2) + "\n"


def _build_case_input(case_dir: Path) -> None:
    """Create minimal input files."""
    input_dir = case_dir / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "media.png").write_bytes(_make_minimal_png())
    (input_dir / "propagation.json").write_text(
        _make_propagation_json(), encoding="utf-8"
    )


def _run_pipeline(case_dir: Path, case_id: str, seed: int = 42) -> str:
    """Run the full analysis pipeline, returning the master_hash.

    Args:
        case_dir: Case root directory.
        case_id: Case identifier.
        seed: Random seed.

    Returns:
        Master hash string from the final manifest.
    """
    from cascade import audit as audit_mod
    from cascade import manifest as manifest_mod
    from cascade.features import run_features
    from cascade.graph import run_graph
    from cascade.ingest import run_ingest
    from cascade.report import pre_render_artefacts, run_report
    from cascade.scoring import run_scoring

    (case_dir / "artefacts").mkdir(exist_ok=True)
    audit_path = case_dir / "audit.jsonl"

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="session",
            event="session.start",
            operation="analysis session started",
            inputs=[str(case_dir / "input")],
            outputs=[],
            seed=seed,
        ),
    )

    run_ingest(case_dir, case_id, audit_path, seed)
    graph_result = run_graph(case_dir, case_id, audit_path, seed)
    feature_result = run_features(
        case_dir, case_id, audit_path, seed, graph=graph_result["graph"]
    )
    run_scoring(
        case_dir, case_id, audit_path, seed, features=feature_result["features"]
    )

    # Pre-render all derived artefacts BEFORE master hash computation
    pre_render_artefacts(case_dir, seed)

    master_hash, pre_pdf_files = manifest_mod.compute_pre_pdf_master_hash(case_dir)

    run_report(
        case_dir,
        case_id,
        audit_path,
        seed,
        master_hash=master_hash,
        analyst="e2e_analyst",
        run_ts="2026-01-01T00:00:00.000000Z",
        manifest_files=[
            {"path": f["path"], "size_bytes": f["size_bytes"], "sha256": f["sha256"]}
            for f in pre_pdf_files
        ],
    )

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="manifest",
            event="manifest.write",
            operation="writing hash manifest",
            inputs=[],
            outputs=[],
            seed=seed,
        ),
    )
    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="session",
            event="session.end",
            operation="analysis session complete",
            inputs=[],
            outputs=[],
            seed=seed,
        ),
    )

    manifest = manifest_mod.build_manifest(case_id, case_dir)
    manifest_mod.write_manifest(manifest, case_dir)

    return manifest["master_hash"]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFullPipelineAndVerify:
    """Integration: full pipeline pass then verify pass."""

    def test_full_pipeline_pass_then_verify_pass(self, tmp_path: Path) -> None:
        """Run analyse then verify on a clean case — must return exit 0."""
        from cascade.verify import run_verify

        case_id = "CASE-E2E-PASS"
        case_dir = tmp_path / case_id
        _build_case_input(case_dir)
        _run_pipeline(case_dir, case_id, seed=42)

        result = run_verify(case_id, cases_dir=tmp_path)
        assert result == 0, f"verify returned {result} on a clean case — expected 0"


class TestTamperDetection:
    """Verify must detect all four tamper scenarios."""

    def test_tamper_modify_artefact_then_verify_fail(self, tmp_path: Path) -> None:
        """Modifying artefacts/features.csv must cause verify to return 1."""
        from cascade.verify import run_verify

        case_id = "CASE-E2E-MOD"
        case_dir = tmp_path / case_id
        _build_case_input(case_dir)
        _run_pipeline(case_dir, case_id, seed=42)

        # Tamper: append a space to features.csv
        features_csv = case_dir / "artefacts" / "features.csv"
        original = features_csv.read_text(encoding="utf-8")
        features_csv.write_text(original + " ", encoding="utf-8")

        result = run_verify(case_id, cases_dir=tmp_path)
        assert (
            result == 1
        ), f"verify returned {result} after modifying features.csv — expected 1"

    def test_tamper_remove_file_then_verify_fail(self, tmp_path: Path) -> None:
        """Removing a tracked artefact must cause verify to return 1."""
        from cascade.verify import run_verify

        case_id = "CASE-E2E-REM"
        case_dir = tmp_path / case_id
        _build_case_input(case_dir)
        _run_pipeline(case_dir, case_id, seed=42)

        # Tamper: remove score.json
        (case_dir / "artefacts" / "score.json").unlink()

        result = run_verify(case_id, cases_dir=tmp_path)
        assert (
            result == 1
        ), f"verify returned {result} after removing score.json — expected 1"

    def test_tamper_extra_file_then_verify_fail(self, tmp_path: Path) -> None:
        """Adding an extra file to artefacts/ must cause verify to return 1."""
        from cascade.verify import run_verify

        case_id = "CASE-E2E-EXT"
        case_dir = tmp_path / case_id
        _build_case_input(case_dir)
        _run_pipeline(case_dir, case_id, seed=42)

        # Tamper: add an untracked file
        (case_dir / "artefacts" / "injected.txt").write_text(
            "injected content", encoding="utf-8"
        )

        result = run_verify(case_id, cases_dir=tmp_path)
        assert (
            result == 1
        ), f"verify returned {result} after adding extra file — expected 1"

    def test_tamper_modify_input_then_verify_fail(self, tmp_path: Path) -> None:
        """Modifying input/media.png must cause verify to return 1."""
        from cascade.verify import run_verify

        case_id = "CASE-E2E-INP"
        case_dir = tmp_path / case_id
        _build_case_input(case_dir)
        _run_pipeline(case_dir, case_id, seed=42)

        # Tamper: overwrite media.png with different bytes
        (case_dir / "input" / "media.png").write_bytes(b"tampered-not-a-png")

        result = run_verify(case_id, cases_dir=tmp_path)
        assert (
            result == 1
        ), f"verify returned {result} after modifying media.png — expected 1"


class TestMasterHashInPdfMatchesManifest:
    """Master hash embedded in PDF must equal manifest.json master_hash."""

    def test_master_hash_in_pdf_matches_manifest(self, tmp_path: Path) -> None:
        """PDF must embed the same master hash as manifest.json.

        Because report.pdf is Z'-excluded from master hash computation, the
        master hash computed before PDF render equals the one in the final
        manifest.json (per Decision 3 and Decision 4).

        This test extracts the master hash from the PDF text and compares
        it to manifest.json.
        """
        import pypdf  # type: ignore[import]

        case_id = "CASE-E2E-MH"
        case_dir = tmp_path / case_id
        _build_case_input(case_dir)
        master_hash_from_pipeline = _run_pipeline(case_dir, case_id, seed=42)

        manifest = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest_master_hash = manifest["master_hash"]

        assert master_hash_from_pipeline == manifest_master_hash, (
            "Pipeline-returned master hash does not match manifest.json: "
            f"{master_hash_from_pipeline[:16]}... vs {manifest_master_hash[:16]}..."
        )

        # Extract from PDF text
        reader = pypdf.PdfReader(str(case_dir / "report.pdf"))
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        assert manifest_master_hash[:32] in pdf_text, (
            "Master hash not found in PDF text. "
            f"Expected prefix: {manifest_master_hash[:32]}"
        )
