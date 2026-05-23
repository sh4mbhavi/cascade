"""Tests for full-pipeline reproducibility.

Two runs with identical inputs and seed must produce:
- Byte-identical PDFs (report.pdf).
- Byte-identical artefacts/* files (graph, features, score, graph_render).
- Identical master_hash in manifest.json.
- Identical manifest.files entries for all non-audit, non-manifest files.

The audit log (audit.jsonl) contains wall-clock timestamps that will differ
between runs; it is therefore NOT expected to be byte-identical. However:
- The audit log's content (with ts fields stripped) must be structurally
  identical across runs.
- The master_hash (Z'-extended: excludes audit.jsonl) must be identical.

See FORENSICS.md §7 for reproducibility requirements.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Test helpers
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
        "post_id": "repro001",
        "author": "repro_user",
        "subreddit": "testforum",
        "created_utc": "2026-03-01T10:00:00Z",
        "title": "Reproducibility test post for CASCADE pipeline",
        "body": "",
        "temporal_completeness": True,
        "crossposts": [],
        "comments": [],
        "account": {
            "created_utc": "2025-01-01T00:00:00Z",
            "karma_at_post": 500,
        },
        "co_engagement_graph": {"nodes": [], "edges": []},
    }
    return json.dumps(data, sort_keys=True, indent=2) + "\n"


def _build_case_input(case_dir: Path) -> None:
    """Create minimal input files for a reproducibility test case."""
    input_dir = case_dir / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "media.png").write_bytes(_make_minimal_png())
    (input_dir / "propagation.json").write_text(
        _make_propagation_json(), encoding="utf-8"
    )


def _run_pipeline(case_dir: Path, case_id: str, seed: int) -> None:
    """Run the full analysis pipeline on a prepared case directory.

    This replicates the logic of cmd_analyse but within tmp_path so tests
    are isolated from the real cases/ directory.

    Args:
        case_dir: Case root directory (input/ must already exist).
        case_id: Case identifier.
        seed: Random seed.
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

    ingest_result = run_ingest(case_dir, case_id, audit_path, seed)  # noqa: F841
    graph_result = run_graph(case_dir, case_id, audit_path, seed)
    feature_result = run_features(
        case_dir, case_id, audit_path, seed, graph=graph_result["graph"]
    )
    run_scoring(
        case_dir, case_id, audit_path, seed, features=feature_result["features"]
    )

    # Stage 5: pre-render all derived artefacts BEFORE master hash
    pre_render_artefacts(case_dir, seed)

    # Read session.start ts (may differ between runs — that's OK for audit.jsonl)
    run_ts = "2026-01-01T00:00:00.000000Z"  # fixed for reproducibility testing
    master_hash, pre_pdf_files = manifest_mod.compute_pre_pdf_master_hash(case_dir)

    run_report(
        case_dir,
        case_id,
        audit_path,
        seed,
        master_hash=master_hash,
        analyst="repro_analyst",
        run_ts=run_ts,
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


def _canonical_audit(audit_path: Path) -> bytes:
    """Return a canonical representation of audit.jsonl with volatile fields stripped.

    The following fields are stripped before comparison:
    - ``ts``: wall-clock timestamps differ legitimately across runs.
    - ``sha256`` in output entries: depends on file content which may include
      the PDF (which embeds audit timestamps, creating a circularity).
    - ``inputs`` for session.start: contains absolute tmp_path which differs.

    Args:
        audit_path: Path to ``audit.jsonl``.

    Returns:
        JSON bytes with volatile fields removed, one entry per line, sorted by
        event name (for order-independence).
    """
    entries = []
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entry: dict[str, Any] = json.loads(line)
        entry.pop("ts", None)
        # Strip chain-hash fields: they cover ts, so they differ legitimately.
        entry.pop("prev_hash", None)
        entry.pop("entry_hash", None)
        # Strip inputs from session.start (contains absolute tmp_path)
        if entry.get("event") == "session.start":
            entry["inputs"] = ["<tmp_path>"]
        # Strip sha256 from outputs (PDF hash depends on audit timestamps)
        for out in entry.get("outputs", []):
            out.pop("sha256", None)
        entries.append(json.dumps(entry, sort_keys=True))
    return "\n".join(sorted(entries)).encode("utf-8")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestReproducibilityFullPipeline:
    """Two runs with identical inputs and seed produce reproducible outputs."""

    def test_reproducibility_artefacts_byte_identical(self, tmp_path: Path) -> None:
        """All artefacts/* files must be byte-identical across two runs.

        This test is the core reproducibility requirement from FORENSICS.md §7.
        The audit log (audit.jsonl) is excluded because it contains wall-clock
        timestamps that legitimately differ between runs.  The master hash
        (Z'-extended, excluding audit.jsonl) is tested separately below.
        """
        case_id = "CASE-REPRO-A"

        # Run 1
        case_dir_1 = tmp_path / "run1" / case_id
        _build_case_input(case_dir_1)
        _run_pipeline(case_dir_1, case_id, seed=42)

        # Run 2
        case_dir_2 = tmp_path / "run2" / case_id
        _build_case_input(case_dir_2)
        _run_pipeline(case_dir_2, case_id, seed=42)

        # Compare all artefacts/* (except any .png that matplotlib may vary —
        # graph_render.png and importance_chart.png are tested by master_hash)
        artefacts_1 = sorted((case_dir_1 / "artefacts").rglob("*"))
        artefacts_2 = sorted((case_dir_2 / "artefacts").rglob("*"))

        names_1 = {p.name for p in artefacts_1 if p.is_file()}
        names_2 = {p.name for p in artefacts_2 if p.is_file()}
        assert names_1 == names_2, f"Artefact file sets differ: {names_1} vs {names_2}"

        for name in sorted(names_1):
            path_1 = case_dir_1 / "artefacts" / name
            path_2 = case_dir_2 / "artefacts" / name
            sha_1 = hashlib.sha256(path_1.read_bytes()).hexdigest()
            sha_2 = hashlib.sha256(path_2.read_bytes()).hexdigest()
            assert sha_1 == sha_2, (
                f"Artefact '{name}' is not byte-identical across runs. "
                f"Run1: {sha_1[:16]}... Run2: {sha_2[:16]}..."
            )

    def test_reproducibility_pdf_byte_identical(self, tmp_path: Path) -> None:
        """report.pdf must be byte-identical across two runs with frozen audit content.

        PDF byte-identity requires the audit log content (embedded in Appendix A) to be
        identical between runs.  Wall-clock timestamps in audit.jsonl mean the raw audit
        log differs between real pipeline runs — this is expected per FORENSICS.md §7.

        This test verifies PDF byte-identity using a frozen (identical) audit log, which
        represents the re-render scenario (re-running report generation from a frozen case
        folder).  The full-pipeline byte-identity test for PDFs is covered by
        test_report.py::TestPdfDeterminism::test_pdf_byte_identical_across_runs, which
        uses a fixture with fixed timestamps.

        For the full pipeline, master_hash equality (not PDF byte equality) is the primary
        forensic reproducibility guarantee — see test_reproducibility_master_hash_identical.
        """
        case_id = "CASE-REPRO-PDF"

        # Build two case dirs with IDENTICAL frozen audit content
        # (to isolate PDF determinism from audit timestamp variability)
        frozen_audit = (
            '{"ts":"2026-01-01T12:00:00.000000Z","case_id":"CASE-REPRO-PDF",'
            '"stage":"session","event":"session.start","operation":"start",'
            '"inputs":[],"outputs":[],"tool_version":"0.5.0-rc1","seed":42}\n'
            '{"ts":"2026-01-01T12:00:01.000000Z","case_id":"CASE-REPRO-PDF",'
            '"stage":"ingest","event":"ingest.complete","operation":"complete",'
            '"inputs":[],"outputs":[{"path":"input/media.png",'
            '"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
            '"phash":"p:aabbccddeeff0011"}],"tool_version":"0.5.0-rc1","seed":42}\n'
        )

        pdfs = []
        for run_n in [1, 2]:
            case_dir = tmp_path / f"run{run_n}" / case_id
            _build_case_input(case_dir)
            (case_dir / "artefacts").mkdir(exist_ok=True)

            # Write frozen audit content (identical across both runs)
            (case_dir / "audit.jsonl").write_text(frozen_audit, encoding="utf-8")

            from cascade.manifest import compute_pre_pdf_master_hash
            from cascade.report import pre_render_artefacts, run_report

            graphml_src = case_dir / "artefacts" / "graph.graphml"
            graphml_src.write_text(
                '<?xml version="1.0"?>'
                '<graphml xmlns="http://graphml.graphdrawing.org/graphml">'
                '<graph id="G" edgedefault="directed">'
                '<node id="p1"/></graph></graphml>',
                encoding="utf-8",
            )
            pre_render_artefacts(case_dir, 42)

            master_hash, files = compute_pre_pdf_master_hash(case_dir)
            run_report(
                case_dir,
                case_id,
                case_dir / "audit.jsonl",
                42,
                master_hash=master_hash,
                analyst="repro_analyst",
                run_ts="2026-01-01T12:00:00.000000Z",  # fixed
                manifest_files=[
                    {
                        "path": f["path"],
                        "size_bytes": f["size_bytes"],
                        "sha256": f["sha256"],
                    }
                    for f in files
                ],
            )
            pdfs.append((case_dir / "report.pdf").read_bytes())

        sha_1 = hashlib.sha256(pdfs[0]).hexdigest()
        sha_2 = hashlib.sha256(pdfs[1]).hexdigest()

        assert sha_1 == sha_2, (
            "report.pdf is not byte-identical across runs with identical inputs/seed. "
            f"Run1: {sha_1[:16]}... Run2: {sha_2[:16]}... "
            "Investigate _patch_pdf_dates() in report.py."
        )

    def test_reproducibility_master_hash_identical(self, tmp_path: Path) -> None:
        """manifest.json master_hash must be identical across runs.

        This is the primary forensic reproducibility property: the master hash
        binds the substantive evidence (input/* + artefacts/*) and must equal
        across identical runs, even though audit.jsonl timestamps differ.
        """
        case_id = "CASE-REPRO-MH"

        case_dir_1 = tmp_path / "run1" / case_id
        _build_case_input(case_dir_1)
        _run_pipeline(case_dir_1, case_id, seed=42)

        case_dir_2 = tmp_path / "run2" / case_id
        _build_case_input(case_dir_2)
        _run_pipeline(case_dir_2, case_id, seed=42)

        manifest_1 = json.loads(
            (case_dir_1 / "manifest.json").read_text(encoding="utf-8")
        )
        manifest_2 = json.loads(
            (case_dir_2 / "manifest.json").read_text(encoding="utf-8")
        )

        assert manifest_1["master_hash"] == manifest_2["master_hash"], (
            "master_hash differs between runs! "
            f"Run1: {manifest_1['master_hash'][:16]}... "
            f"Run2: {manifest_2['master_hash'][:16]}..."
        )

    def test_reproducibility_audit_structural_identical(self, tmp_path: Path) -> None:
        """Audit log structural content (excluding timestamps) must be identical.

        Wall-clock timestamps differ legitimately. The structure — stages, events,
        operations, seeds — must be identical for forensic auditability.
        """
        case_id = "CASE-REPRO-AUD"

        case_dir_1 = tmp_path / "run1" / case_id
        _build_case_input(case_dir_1)
        _run_pipeline(case_dir_1, case_id, seed=42)

        case_dir_2 = tmp_path / "run2" / case_id
        _build_case_input(case_dir_2)
        _run_pipeline(case_dir_2, case_id, seed=42)

        canonical_1 = _canonical_audit(case_dir_1 / "audit.jsonl")
        canonical_2 = _canonical_audit(case_dir_2 / "audit.jsonl")

        assert canonical_1 == canonical_2, (
            "Audit log structural content (ts-stripped) differs between runs. "
            "This indicates a non-deterministic pipeline stage."
        )

    def test_reproducibility_manifest_files_non_audit_identical(
        self, tmp_path: Path
    ) -> None:
        """manifest.files entries for non-audit, non-manifest files must be identical.

        audit.jsonl entry may differ (different SHA-256 due to timestamps).
        manifest.json entry's created_at will differ.
        All other entries must be byte-for-byte identical.
        """
        case_id = "CASE-REPRO-MF"

        case_dir_1 = tmp_path / "run1" / case_id
        _build_case_input(case_dir_1)
        _run_pipeline(case_dir_1, case_id, seed=42)

        case_dir_2 = tmp_path / "run2" / case_id
        _build_case_input(case_dir_2)
        _run_pipeline(case_dir_2, case_id, seed=42)

        manifest_1 = json.loads(
            (case_dir_1 / "manifest.json").read_text(encoding="utf-8")
        )
        manifest_2 = json.loads(
            (case_dir_2 / "manifest.json").read_text(encoding="utf-8")
        )

        files_1 = {f["path"]: f for f in manifest_1["files"]}
        files_2 = {f["path"]: f for f in manifest_2["files"]}

        # audit.jsonl: timestamps differ between runs (expected).
        # report.pdf: contains Appendix A which embeds audit log timestamps,
        #   so it also differs in full-pipeline runs with real wall-clock times.
        #   PDF byte-identity for frozen inputs is tested in test_report.py.
        skip = {"audit.jsonl", "report.pdf"}
        for path, entry_1 in files_1.items():
            if path in skip:
                continue
            assert path in files_2, f"File '{path}' missing from run 2 manifest"
            assert entry_1["sha256"] == files_2[path]["sha256"], (
                f"SHA-256 for '{path}' differs between runs: "
                f"{entry_1['sha256'][:16]}... vs {files_2[path]['sha256'][:16]}..."
            )
