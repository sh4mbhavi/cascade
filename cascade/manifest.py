r"""SHA-256 file hashing, hash manifest builder, and master hash computation.

The master hash is computed from a canonical string compatible with
``sha256sum -c``, so examiners can verify without CASCADE installed.

Master-hash semantics (Z'-extended):
    ``compute_master_hash`` excludes ``report.pdf``, ``manifest.json``, and
    ``audit.jsonl`` from the canonical ``<sha256>  <path>\n`` string.  These
    three files are still present in ``manifest.files`` with their individual
    SHA-256 entries (for per-file tamper detection), but they are not bound
    into the master hash.  This design means:

    * The master hash can be computed **before** the PDF is rendered, so the
      PDF can embed it on the cover page and every page footer.
    * Re-writing ``manifest.json`` and ``audit.jsonl`` (which happen *after*
      PDF render) does not invalidate the master hash.
    * Substantive evidence — ``input/*`` and ``artefacts/*`` — is bound.
    * Presentation/procedural artefacts (PDF, manifest itself, audit log) are
      individually tamper-detected via their per-file SHA-256 entries.

    Examiners who want to verify the substantive evidence canonically can
    reconstruct the master-hash string by running::

        sha256sum input/* artefacts/* | sort -k2 | sha256sum

    (excluding report.pdf, manifest.json, audit.jsonl).
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, TypedDict

from cascade.audit import read_chain_head
from cascade.config import AUDIT_FILENAME, HASH_CHUNK_BYTES, MANIFEST_FILENAME, VERSION

# Files excluded from master-hash canonical string (Z'-extended exclusions).
# These files are still included in manifest.files for per-file tamper
# detection; they are simply not bound into the master hash value.
MASTER_HASH_EXCLUDED: frozenset[str] = frozenset(
    {"report.pdf", "manifest.json", "audit.jsonl"}
)


class ManifestFile(TypedDict):
    """A single file entry in the hash manifest."""

    path: str
    size_bytes: int
    sha256: str


class Manifest(TypedDict):
    """The full hash manifest for a case."""

    case_id: str
    tool_version: str
    created_at: str
    files: list[ManifestFile]
    master_hash: str
    audit_chain_head: str


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 of a file using 64 KB chunks.

    Args:
        path: Path to the file.

    Returns:
        Lowercase hex-encoded SHA-256 digest, no separators.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(HASH_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def compute_master_hash(files: list[ManifestFile]) -> str:
    """Compute the master hash from a list of manifest file entries.

    Z'-extended semantics: excludes ``report.pdf``, ``manifest.json``, and
    ``audit.jsonl`` from the canonical string (see module docstring for
    rationale).  All three files may still be present in ``manifest.files``
    with their individual SHA-256 entries for per-file tamper detection.

    Sorts the remaining files by path (lexical ASCII), builds a canonical
    string in ``<sha256>  <path>`` format (two spaces, like ``sha256sum``),
    then takes SHA-256 of that string.

    Args:
        files: List of manifest file entries (path + sha256 at minimum).
            Entries whose ``path`` basename is in :data:`MASTER_HASH_EXCLUDED`
            are silently skipped.

    Returns:
        Lowercase hex-encoded SHA-256 of the canonical string.
    """
    substantive = [
        f for f in files if f["path"].split("/")[-1] not in MASTER_HASH_EXCLUDED
    ]
    sorted_files = sorted(substantive, key=lambda x: x["path"])
    canonical = "".join(f"{f['sha256']}  {f['path']}\n" for f in sorted_files)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_case_files(case_dir: Path) -> list[ManifestFile]:
    """Hash every file in ``case_dir`` except ``manifest.json`` itself.

    Used internally by :func:`build_manifest` and :func:`compute_pre_pdf_master_hash`.

    Args:
        case_dir: Path to the case root directory.

    Returns:
        Sorted list of :class:`ManifestFile` entries (sorted by path).
    """
    files: list[ManifestFile] = []
    for path in sorted(case_dir.rglob("*")):
        if path.is_file() and path.name != MANIFEST_FILENAME:
            rel = path.relative_to(case_dir).as_posix()
            files.append(
                ManifestFile(
                    path=rel,
                    size_bytes=path.stat().st_size,
                    sha256=sha256_file(path),
                )
            )
    return files


def compute_pre_pdf_master_hash(case_dir: Path) -> tuple[str, list[ManifestFile]]:
    """Compute the master hash from current case files, excluding Z' artefacts.

    Called **before** PDF render so the master hash can be embedded in the PDF
    (cover page, every footer).  Because :func:`compute_master_hash` uses
    Z'-extended semantics (``report.pdf``, ``manifest.json``, ``audit.jsonl``
    excluded from canonical string), the same master hash value is valid both
    before and after the PDF is written.

    Args:
        case_dir: Path to the case root directory.

    Returns:
        Tuple of (master_hash_hex, file_list) where ``file_list`` contains all
        hashed files including the three Z'-excluded files (they will populate
        ``manifest.files`` for per-file tamper detection).
    """
    files = hash_case_files(case_dir)
    master = compute_master_hash(files)
    return master, files


def build_manifest(case_id: str, case_dir: Path) -> Manifest:
    """Walk the case folder and build a hash manifest.

    Covers every file in ``case_dir`` except ``manifest.json`` itself.
    Files are hashed in the order they are found (glob), then sorted by
    path for the master hash computation.

    Note: this function is called *after* PDF render in the normal pipeline.
    The master hash is Z'-extended (report.pdf, manifest.json, audit.jsonl
    excluded from the canonical string per :func:`compute_master_hash`), so
    the master hash value equals the one computed pre-render.

    Args:
        case_id: Case identifier string.
        case_dir: Path to the case root directory.

    Returns:
        A :class:`Manifest` dict ready to be serialised.
    """
    files = hash_case_files(case_dir)
    master = compute_master_hash(files)
    return Manifest(
        case_id=case_id,
        tool_version=VERSION,
        created_at=datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        ),
        files=files,
        master_hash=master,
        audit_chain_head=read_chain_head(case_dir / AUDIT_FILENAME),
    )


def write_manifest(manifest: Manifest, case_dir: Path) -> Path:
    """Serialise a manifest to ``manifest.json`` in the case directory.

    Args:
        manifest: The manifest dict to write.
        case_dir: Path to the case root directory.

    Returns:
        Path to the written ``manifest.json``.
    """
    path = case_dir / MANIFEST_FILENAME
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    return path


def validate_manifest_schema(data: Any) -> None:
    """Check that a loaded manifest dict has the required keys.

    Args:
        data: Parsed JSON object (should be a dict).

    Raises:
        ValueError: If required keys are missing or types are wrong.
    """
    required = {"case_id", "tool_version", "created_at", "files", "master_hash", "audit_chain_head"}
    if not isinstance(data, dict):
        raise ValueError("Manifest must be a JSON object")
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Manifest missing required keys: {sorted(missing)}")
    if not isinstance(data["files"], list):
        raise ValueError("Manifest 'files' must be a list")
