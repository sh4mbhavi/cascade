"""Tests for cascade.manifest — SHA-256 hashing, manifest building, master hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cascade.manifest import (
    MASTER_HASH_EXCLUDED,
    ManifestFile,
    build_manifest,
    compute_master_hash,
    compute_pre_pdf_master_hash,
    sha256_file,
    validate_manifest_schema,
    write_manifest,
)

# Pinned canonical string for known inputs (64 'a' chars + 64 'b' chars).
# Recomputing this from scratch ensures the algorithm is correct.
_CANONICAL = "a" * 64 + "  a.txt\n" + "b" * 64 + "  b.txt\n"
PINNED_MASTER_HASH: str = hashlib.sha256(_CANONICAL.encode("utf-8")).hexdigest()


class TestSha256File:
    """Tests for sha256_file chunked hashing."""

    def test_known_content(self, tmp_path: Path) -> None:
        """sha256_file must match hashlib for a small known input."""
        f = tmp_path / "test.txt"
        f.write_bytes(b"hello")
        expected = hashlib.sha256(b"hello").hexdigest()
        assert sha256_file(f) == expected

    def test_empty_file(self, tmp_path: Path) -> None:
        """sha256_file must return the SHA-256 of an empty byte sequence."""
        f = tmp_path / "empty.txt"
        f.write_bytes(b"")
        expected = hashlib.sha256(b"").hexdigest()
        assert sha256_file(f) == expected

    def test_large_file_chunked(self, tmp_path: Path) -> None:
        """File larger than one chunk still hashes correctly."""
        data = b"x" * (65536 * 3 + 100)
        f = tmp_path / "big.bin"
        f.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        assert sha256_file(f) == expected


class TestComputeMasterHash:
    """Tests for the compute_master_hash canonical-string algorithm."""

    def test_pinned_value(self) -> None:
        """Master hash must match the independently computed pinned constant."""
        files = [
            ManifestFile(path="b.txt", size_bytes=1, sha256="b" * 64),
            ManifestFile(path="a.txt", size_bytes=1, sha256="a" * 64),
        ]
        assert compute_master_hash(files) == PINNED_MASTER_HASH

    def test_order_independent(self) -> None:
        """Sorting is internal — order of input list must not matter."""
        files_ab = [
            ManifestFile(path="a.txt", size_bytes=1, sha256="a" * 64),
            ManifestFile(path="b.txt", size_bytes=1, sha256="b" * 64),
        ]
        files_ba = [
            ManifestFile(path="b.txt", size_bytes=1, sha256="b" * 64),
            ManifestFile(path="a.txt", size_bytes=1, sha256="a" * 64),
        ]
        assert compute_master_hash(files_ab) == compute_master_hash(files_ba)

    def test_different_content_different_hash(self) -> None:
        """Different file hashes must produce a different master hash."""
        files_a = [ManifestFile(path="x.txt", size_bytes=1, sha256="a" * 64)]
        files_b = [ManifestFile(path="x.txt", size_bytes=1, sha256="b" * 64)]
        assert compute_master_hash(files_a) != compute_master_hash(files_b)

    def test_z_prime_excluded_files_not_in_canonical_string(self) -> None:
        """Z'-excluded files must not affect the master hash value."""
        substantive = [
            ManifestFile(path="input/media.png", size_bytes=100, sha256="c" * 64)
        ]
        excluded = [
            ManifestFile(path="report.pdf", size_bytes=1000, sha256="d" * 64),
            ManifestFile(path="manifest.json", size_bytes=50, sha256="e" * 64),
            ManifestFile(path="audit.jsonl", size_bytes=200, sha256="f" * 64),
        ]
        # Master hash with only substantive files
        hash_without = compute_master_hash(substantive)
        # Master hash with substantive + excluded (excluded must be ignored)
        hash_with = compute_master_hash(substantive + excluded)
        assert hash_without == hash_with

    def test_z_prime_constant_contains_correct_names(self) -> None:
        """MASTER_HASH_EXCLUDED must contain exactly the three Z'-excluded filenames."""
        assert "report.pdf" in MASTER_HASH_EXCLUDED
        assert "manifest.json" in MASTER_HASH_EXCLUDED
        assert "audit.jsonl" in MASTER_HASH_EXCLUDED
        assert len(MASTER_HASH_EXCLUDED) == 3

    def test_z_prime_excluded_still_in_manifest_files(self, tmp_path: Path) -> None:
        """report.pdf, audit.jsonl must appear in manifest.files despite being Z'-excluded."""
        (tmp_path / "input").mkdir()
        (tmp_path / "input" / "media.png").write_bytes(b"fake-png")
        (tmp_path / "audit.jsonl").write_text('{"event":"test"}\n', encoding="utf-8")
        (tmp_path / "report.pdf").write_bytes(b"fake-pdf")
        manifest = build_manifest("CASE-Z", tmp_path)
        file_paths = [f["path"] for f in manifest["files"]]
        assert "audit.jsonl" in file_paths
        assert "report.pdf" in file_paths
        # But master_hash must not change when we add/change the PDF
        (tmp_path / "report.pdf").write_bytes(b"modified-fake-pdf")
        manifest2 = build_manifest("CASE-Z", tmp_path)
        assert manifest["master_hash"] == manifest2["master_hash"]

    def test_compute_pre_pdf_master_hash_stable(self, tmp_path: Path) -> None:
        """Pre-PDF master hash must equal post-PDF build_manifest master_hash."""
        (tmp_path / "artefacts").mkdir()
        (tmp_path / "artefacts" / "features.csv").write_text("a,b\n1,2\n")
        hash_pre, files = compute_pre_pdf_master_hash(tmp_path)
        # Now add report.pdf (simulating post-PDF state)
        (tmp_path / "report.pdf").write_bytes(b"fake-pdf-content")
        manifest = build_manifest("CASE-PRE", tmp_path)
        # Master hash must be unchanged because report.pdf is Z'-excluded
        assert hash_pre == manifest["master_hash"]


class TestBuildManifest:
    """Tests for the build_manifest case-folder walker."""

    def test_excludes_manifest_json(self, tmp_path: Path) -> None:
        """manifest.json must be excluded from its own file list."""
        (tmp_path / "a.txt").write_text("hello")
        (tmp_path / "manifest.json").write_text("{}")  # should be excluded
        manifest = build_manifest("CASE-X", tmp_path)
        paths = [f["path"] for f in manifest["files"]]
        assert "manifest.json" not in paths
        assert "a.txt" in paths

    def test_all_files_have_sha256(self, tmp_path: Path) -> None:
        """Every file entry must carry a 64-char hex SHA-256 digest."""
        (tmp_path / "x.bin").write_bytes(b"\x00\xff")
        manifest = build_manifest("CASE-X", tmp_path)
        for f in manifest["files"]:
            assert len(f["sha256"]) == 64
            assert all(c in "0123456789abcdef" for c in f["sha256"])

    def test_master_hash_matches_files(self, tmp_path: Path) -> None:
        """master_hash must equal compute_master_hash over the files list."""
        (tmp_path / "a.txt").write_bytes(b"alpha")
        (tmp_path / "b.txt").write_bytes(b"beta")
        manifest = build_manifest("CASE-X", tmp_path)
        expected = compute_master_hash(manifest["files"])
        assert manifest["master_hash"] == expected

    def test_correct_case_id_and_version(self, tmp_path: Path) -> None:
        """Manifest must carry the supplied case_id and a tool_version."""
        (tmp_path / "f.txt").write_bytes(b"data")
        manifest = build_manifest("CASE-HELLO", tmp_path)
        assert manifest["case_id"] == "CASE-HELLO"
        assert "tool_version" in manifest


class TestWriteManifest:
    """Tests for the write_manifest serialiser."""

    def test_writes_valid_json(self, tmp_path: Path) -> None:
        """Written manifest.json must be valid JSON with the correct case_id."""
        (tmp_path / "f.txt").write_bytes(b"x")
        manifest = build_manifest("CASE-W", tmp_path)
        path = write_manifest(manifest, tmp_path)
        assert path.exists()
        with open(path, encoding="utf-8") as fh:
            parsed = json.load(fh)
        assert parsed["case_id"] == "CASE-W"


class TestValidateManifestSchema:
    """Tests for the validate_manifest_schema checker."""

    def test_valid_manifest_passes(self) -> None:
        """A fully populated manifest dict must not raise."""
        data = {
            "case_id": "X",
            "tool_version": "0.1.0",
            "created_at": "2026-01-01T00:00:00.000000Z",
            "files": [],
            "master_hash": "a" * 64,
            "audit_chain_head": "0" * 64,
        }
        validate_manifest_schema(data)  # must not raise

    def test_missing_key_raises(self) -> None:
        """A manifest with missing required keys must raise ValueError."""
        with pytest.raises(ValueError, match="missing required keys"):
            validate_manifest_schema({"case_id": "X"})

    def test_not_a_dict_raises(self) -> None:
        """A non-dict payload must raise ValueError."""
        with pytest.raises(ValueError, match="JSON object"):
            validate_manifest_schema([])

    def test_files_not_list_raises(self) -> None:
        """A non-list 'files' value must raise ValueError."""
        data = {
            "case_id": "X",
            "tool_version": "0.1.0",
            "created_at": "now",
            "files": "not-a-list",
            "master_hash": "x",
            "audit_chain_head": "0" * 64,
        }
        with pytest.raises(ValueError, match="list"):
            validate_manifest_schema(data)
