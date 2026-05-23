"""Stage 1: Hash input media and write audit log entry.

SHA-256 anchors the chain of custody. pHash enables repost detection
across compression variants. Both are computed once, at ingest, before
any transformation.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TypedDict

import imagehash
from PIL import Image
from rich.console import Console

from cascade import audit as audit_mod
from cascade.config import TERMINAL_WIDTH
from cascade.manifest import sha256_file

console = Console()


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


class IngestResult(TypedDict):
    """Output of Stage 1."""

    media_path: str
    sha256: str
    phash: str


def run_ingest(
    case_dir: Path,
    case_id: str,
    audit_path: Path,
    seed: int,
    input_dir: Path | None = None,
) -> IngestResult:
    """Run Stage 1: hash input media (SHA-256 + pHash).

    Args:
        case_dir: Path to case directory.
        case_id: Case identifier string.
        audit_path: Path to ``audit.jsonl``.
        seed: Random seed for this run.
        input_dir: Directory containing ``media.png``. Defaults to
            ``case_dir / "input"``.

    Returns:
        :class:`IngestResult` with media path and computed hashes.

    Raises:
        FileNotFoundError: If ``media.png`` is not found in ``input_dir``.
    """
    t0 = time.monotonic()
    console.print(_rule("─── STAGE 1: Ingest "))

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="ingest",
            event="ingest.begin",
            operation="begin media hashing",
            inputs=[],
            outputs=[],
            seed=seed,
        ),
    )

    resolved_input = input_dir if input_dir is not None else case_dir / "input"
    media_path = resolved_input / "media.png"
    if not media_path.exists():
        raise FileNotFoundError(f"Input media not found: {media_path}")

    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Hashing media:        [dim]{media_path.name}[/dim]"
    )

    digest = sha256_file(media_path)
    console.print(f"    SHA-256:              [dim]{digest[:12]}...[/dim]")

    img = Image.open(media_path)
    phash_val = f"p:{imagehash.phash(img)}"
    console.print(f"    pHash:                [dim]{phash_val}[/dim]")

    try:
        rel_path = media_path.relative_to(case_dir).as_posix()
    except ValueError:
        rel_path = media_path.as_posix()
    output: audit_mod.AuditOutput = {
        "path": rel_path,
        "sha256": digest,
        "phash": phash_val,
    }

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="ingest",
            event="ingest.complete",
            operation=f"sha256+phash on {rel_path}",
            inputs=[rel_path],
            outputs=[output],
            seed=seed,
        ),
    )

    console.print("[green][+][/green] Audit entry written:  ingest.complete")
    elapsed = time.monotonic() - t0
    console.print(_rule(f"─── STAGE 1 complete ({elapsed:.2f}s) "))
    console.print()

    return IngestResult(media_path=rel_path, sha256=digest, phash=phash_val)
