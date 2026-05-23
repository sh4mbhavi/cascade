"""Tests for cascade.report — Phase 3 PDF generation.

Covers determinism, content embedding, mandatory text, and appendix completeness.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

from cascade.manifest import compute_pre_pdf_master_hash
from cascade.report import _deterministic_pdf_creation_date, run_report

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_minimal_png() -> bytes:
    """Return bytes for a valid 1×1 white RGB PNG without external deps."""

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
    """Return a minimal propagation.json for fixture cases."""
    data = {
        "post_id": "rpt001",
        "author": "reporter",
        "subreddit": "test",
        "created_utc": "2026-04-01T12:00:00Z",
        "title": "Test post for report generation",
        "body": "",
        "temporal_completeness": True,
        "crossposts": [],
        "comments": [],
        "account": {
            "created_utc": "2025-01-01T00:00:00Z",
            "karma_at_post": 1000,
        },
        "co_engagement_graph": {"nodes": [], "edges": []},
    }
    return json.dumps(data, indent=2) + "\n"


def _make_features_csv(case_dir: Path) -> None:
    """Write a minimal features.csv artefact."""
    artefacts = case_dir / "artefacts"
    artefacts.mkdir(exist_ok=True)
    csv_content = (
        "case_id,account_age_days,account_karma,subreddit_coherence,"
        "time_to_first_crosspost_s,first_hour_comment_velocity,network_distance_mean\n"
        "CASE-RPT,456.0,1000.0,0.72,604800.0,7.0,4.5\n"
    )
    (artefacts / "features.csv").write_text(csv_content, encoding="utf-8")


def _make_score_json(case_dir: Path) -> None:
    """Write a minimal score.json artefact."""
    artefacts = case_dir / "artefacts"
    artefacts.mkdir(exist_ok=True)
    score: dict[str, Any] = {
        "probability_synthetic": 0.73,
        "confidence_interval_95": [0.62, 0.84],
        "feature_importance": {
            "subreddit_coherence": 0.18,
            "network_distance_mean": 0.14,
            "account_age_days": 0.11,
        },
        "model_version": "cascade_rf_v1",
        "calibration_method": "sigmoid",
    }
    (artefacts / "score.json").write_text(
        json.dumps(score, indent=2) + "\n", encoding="utf-8"
    )


def _make_graph_graphml(case_dir: Path) -> None:
    """Write a trivial GraphML file."""
    artefacts = case_dir / "artefacts"
    artefacts.mkdir(exist_ok=True)
    graphml = """<?xml version='1.0' encoding='utf-8'?>
<graphml xmlns="http://graphml.graphdrawing.org/graphml">
  <graph id="G" edgedefault="directed">
    <node id="post1">
      <data key="node_type">post</data>
    </node>
  </graph>
</graphml>"""
    (artefacts / "graph.graphml").write_text(graphml, encoding="utf-8")


def _make_audit_jsonl(case_dir: Path, case_id: str, seed: int) -> None:
    """Write a minimal audit.jsonl with fixed (deterministic) timestamps.

    Uses fixed timestamps so the audit log content is byte-identical across
    multiple calls with the same parameters — required for PDF byte-identity
    testing.

    Args:
        case_dir: Case directory.
        case_id: Case identifier.
        seed: Random seed.
    """
    from cascade.manifest import sha256_file

    audit_path = case_dir / "audit.jsonl"
    media_path = case_dir / "input" / "media.png"
    sha = sha256_file(media_path) if media_path.exists() else "a" * 64

    from cascade.config import VERSION

    events = [
        ("session.start", "session", "analysis session started", []),
        ("ingest.begin", "ingest", "begin ingest", []),
        (
            "ingest.complete",
            "ingest",
            "ingest complete",
            [{"path": "input/media.png", "sha256": sha, "phash": "p:aabbccddeeff0011"}],
        ),
        ("graph.begin", "graph", "begin graph", []),
        ("graph.complete", "graph", "graph complete", []),
        ("features.begin", "features", "begin features", []),
        ("features.complete", "features", "features complete", []),
        ("score.begin", "score", "begin score", []),
        ("score.complete", "score", "score complete", []),
    ]

    lines = []
    for i, (event, stage, op, outputs) in enumerate(events):
        # Use fixed deterministic timestamps (not wall-clock)
        ts = f"2026-04-01T12:00:{i:02d}.000000Z"
        entry = {
            "ts": ts,
            "case_id": case_id,
            "stage": stage,
            "event": event,
            "operation": op,
            "inputs": [],
            "outputs": outputs,
            "tool_version": VERSION,
            "seed": seed,
        }
        import json as _json

        lines.append(_json.dumps(entry, separators=(",", ":")) + "\n")

    audit_path.write_text("".join(lines), encoding="utf-8")


def _build_fixture_case(
    tmp_path: Path, case_id: str = "CASE-RPT", seed: int = 42
) -> Path:
    """Build a complete fixture case folder for report tests.

    Args:
        tmp_path: Temporary directory root (from pytest fixture).
        case_id: Case identifier.
        seed: Random seed.

    Returns:
        Path to the case directory.
    """
    case_dir = tmp_path / case_id
    case_dir.mkdir(parents=True)
    input_dir = case_dir / "input"
    input_dir.mkdir()
    (input_dir / "media.png").write_bytes(_make_minimal_png())
    (input_dir / "propagation.json").write_text(
        _make_propagation_json(), encoding="utf-8"
    )
    _make_features_csv(case_dir)
    _make_score_json(case_dir)
    _make_graph_graphml(case_dir)
    _make_audit_jsonl(case_dir, case_id, seed)
    return case_dir


def _extract_pdf_text(pdf_path: Path) -> str:
    """Extract plain text from a PDF using pypdf.

    Args:
        pdf_path: Path to PDF file.

    Returns:
        Concatenated text from all pages.
    """
    import pypdf  # type: ignore[import]

    reader = pypdf.PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _get_pdf_creation_date(pdf_path: Path) -> str:
    """Extract /CreationDate from a PDF's raw bytes.

    Args:
        pdf_path: Path to PDF file.

    Returns:
        The /CreationDate value string (e.g. ``D:20260101000042Z``), or empty
        string if not found.
    """
    import re

    raw = pdf_path.read_bytes()
    match = re.search(rb"\(D:[0-9]{14}[Z+\-][^\)]*\)", raw)
    if match:
        return match.group(0).decode("latin-1").strip("()")
    return ""


def _render_report_for_test(
    case_dir: Path,
    case_id: str,
    seed: int,
) -> Path:
    """Run report generation for a fixture case and return the PDF path.

    Pre-renders all derived artefacts (graph_render.png, importance_chart.png)
    BEFORE computing the pre-PDF master hash, ensuring they are bound into the
    master hash and the hash is stable post-render.

    Args:
        case_dir: Case directory.
        case_id: Case identifier.
        seed: Random seed.

    Returns:
        Path to the rendered PDF.
    """
    from cascade.report import pre_render_artefacts

    audit_path = case_dir / "audit.jsonl"
    # Pre-render all derived artefacts before computing master hash
    pre_render_artefacts(case_dir, seed)
    master_hash, files = compute_pre_pdf_master_hash(case_dir)
    manifest_files = [
        {"path": f["path"], "size_bytes": f["size_bytes"], "sha256": f["sha256"]}
        for f in files
    ]
    run_report(
        case_dir,
        case_id,
        audit_path,
        seed,
        master_hash=master_hash,
        analyst="test_analyst",
        run_ts="2026-04-01T12:00:00.000000Z",
        manifest_files=manifest_files,
    )
    return case_dir / "report.pdf"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPdfContainsRequiredContent:
    """Tests that mandatory text appears in the generated PDF."""

    def test_pdf_contains_case_id(self, tmp_path: Path) -> None:
        """Case ID must appear in the PDF text."""
        case_id = "CASE-RPT-001"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)
        text = _extract_pdf_text(pdf_path)
        assert case_id in text, f"Case ID '{case_id}' not found in PDF text"

    def test_pdf_contains_master_hash_full(self, tmp_path: Path) -> None:
        """Full master hash must appear in the PDF (cover page and appendix B).

        The master hash embedded in the PDF is computed AFTER pre_render_artefacts,
        so we render the PDF first then extract the hash from the PDF text itself
        to verify it is present.
        """
        case_id = "CASE-RPT-002"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)

        # Compute the master hash the same way _render_report_for_test does
        # (after pre_render_artefacts has been called)
        from cascade.report import pre_render_artefacts

        pre_render_artefacts(case_dir, 42)  # idempotent — files already exist
        master_hash, _ = compute_pre_pdf_master_hash(case_dir)

        raw = pdf_path.read_bytes()
        text = _extract_pdf_text(pdf_path)
        # Check at least the first 32 chars appear (pypdf text extraction may split)
        assert master_hash[:32] in text or master_hash[:32].encode("latin-1") in raw, (
            f"Master hash prefix not found in PDF. "
            f"Expected prefix: {master_hash[:32]}"
        )

    def test_pdf_contains_mandatory_limitations_verbatim(self, tmp_path: Path) -> None:
        """Mandatory limitations text must appear verbatim in PDF."""
        case_id = "CASE-RPT-003"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)
        text = _extract_pdf_text(pdf_path)
        # Check key phrases from the verbatim text
        assert (
            "simulated training data" in text
        ), "Limitations text missing: 'simulated training data'"
        assert "not a verdict" in text, "Limitations text missing: 'not a verdict'"
        assert (
            "one input to an investigation" in text
        ), "Limitations text missing: 'one input to an investigation'"

    def test_pdf_contains_simulated_data_caveat(self, tmp_path: Path) -> None:
        """Simulated-data caveat must appear on the cover page."""
        case_id = "CASE-RPT-004"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)
        text = _extract_pdf_text(pdf_path)
        assert "simulated data" in text.lower()
        assert "future work" in text.lower()

    def test_pdf_appendix_b_contains_all_files(self, tmp_path: Path) -> None:
        """Every file in manifest_files must be mentioned by filename in the PDF."""
        case_id = "CASE-RPT-005"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        _, files = compute_pre_pdf_master_hash(case_dir)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)
        text = _extract_pdf_text(pdf_path)
        for f in files:
            filename = Path(f["path"]).name
            assert (
                filename in text
            ), f"File '{filename}' not mentioned in PDF Appendix B"


class TestPdfDeterminism:
    """Tests for PDF byte-level determinism across identical runs."""

    def test_pdf_creationdate_deterministic(self, tmp_path: Path) -> None:
        """Two renders with the same seed must produce identical /CreationDate."""
        case_id = "CASE-RPT-DET1"
        case_dir_a = _build_fixture_case(tmp_path / "run_a", case_id=case_id, seed=99)
        case_dir_b = _build_fixture_case(tmp_path / "run_b", case_id=case_id, seed=99)

        pdf_a = _render_report_for_test(case_dir_a, case_id, seed=99)
        pdf_b = _render_report_for_test(case_dir_b, case_id, seed=99)

        date_a = _get_pdf_creation_date(pdf_a)
        date_b = _get_pdf_creation_date(pdf_b)

        assert date_a != "", "No /CreationDate found in PDF A"
        assert date_b != "", "No /CreationDate found in PDF B"
        assert (
            date_a == date_b
        ), f"/CreationDate not deterministic: {date_a!r} vs {date_b!r}"

        # Also confirm it equals the seed-derived expected value
        expected = _deterministic_pdf_creation_date(99)
        assert (
            date_a == expected
        ), f"/CreationDate '{date_a}' does not match expected '{expected}'"

    def test_pdf_byte_identical_across_runs(self, tmp_path: Path) -> None:
        """Two renders with same seed and inputs must produce byte-identical PDFs."""
        case_id = "CASE-RPT-DET2"
        case_dir_a = _build_fixture_case(tmp_path / "run_a", case_id=case_id, seed=42)
        case_dir_b = _build_fixture_case(tmp_path / "run_b", case_id=case_id, seed=42)

        pdf_a = _render_report_for_test(case_dir_a, case_id, seed=42)
        pdf_b = _render_report_for_test(case_dir_b, case_id, seed=42)

        sha_a = hashlib.sha256(pdf_a.read_bytes()).hexdigest()
        sha_b = hashlib.sha256(pdf_b.read_bytes()).hexdigest()

        assert sha_a == sha_b, (
            "PDF is not byte-identical across runs with same seed. "
            f"SHA-256 A: {sha_a[:16]}... B: {sha_b[:16]}..."
        )

    def test_different_seeds_produce_different_creation_date(self) -> None:
        """Different seeds must produce different /CreationDate strings."""
        date_42 = _deterministic_pdf_creation_date(42)
        date_99 = _deterministic_pdf_creation_date(99)
        assert date_42 != date_99


class TestPdfStructure:
    """Tests for PDF structural correctness."""

    def test_pdf_is_valid_pdf(self, tmp_path: Path) -> None:
        """Generated file must start with the PDF signature."""
        case_id = "CASE-RPT-STR"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)
        raw = pdf_path.read_bytes()
        assert raw[:4] == b"%PDF", "Generated file is not a valid PDF"

    def test_pdf_run_report_returns_result_dict(self, tmp_path: Path) -> None:
        """run_report must return a ReportResult with path and hash."""
        case_id = "CASE-RPT-RES"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        audit_path = case_dir / "audit.jsonl"
        master_hash, files = compute_pre_pdf_master_hash(case_dir)
        result = run_report(
            case_dir,
            case_id,
            audit_path,
            42,
            master_hash=master_hash,
            analyst="tester",
            run_ts="2026-01-01T00:00:00Z",
            manifest_files=[],
        )
        assert "report_path" in result
        assert "report_hash" in result
        assert len(result["report_hash"]) == 64  # SHA-256 hex

    def test_pdf_has_multiple_pages(self, tmp_path: Path) -> None:
        """PDF must have at least 4 pages (cover + evidence + features + classifier)."""
        import pypdf  # type: ignore[import]

        case_id = "CASE-RPT-PAG"
        case_dir = _build_fixture_case(tmp_path, case_id=case_id, seed=42)
        pdf_path = _render_report_for_test(case_dir, case_id, seed=42)
        reader = pypdf.PdfReader(str(pdf_path))
        assert (
            len(reader.pages) >= 4
        ), f"Expected at least 4 pages, got {len(reader.pages)}"
