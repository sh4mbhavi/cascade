"""The ``cascade verify`` subcommand.

Walks a case folder, recomputes every SHA-256, and compares against the
stored manifest. Detects modified, missing, and extra files.

Exit codes:
    0 — all hashes match
    1 — any mismatch, missing file, or extra file
    2 — manifest.json not found
    3 — manifest schema invalid
"""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from cascade import audit as audit_mod
from cascade import manifest as manifest_mod
from cascade.config import AUDIT_FILENAME, CASES_DIR, MANIFEST_FILENAME, TERMINAL_WIDTH

console = Console()


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


def run_verify(case_id: str, cases_dir: Path | None = None) -> int:
    """Verify a case folder against its hash manifest.

    Steps:
        1. Load manifest.json — exit 2 if missing.
        2. Validate schema — exit 3 if invalid.
        3. Recompute SHA-256 for each file in the manifest.
        4. Walk the case folder for files not listed in the manifest.
        5. Recompute the master hash and compare.
        6. Print results and return exit code.

    Args:
        case_id: Case identifier string.
        cases_dir: Override for the cases root directory (used in tests).
            Defaults to :data:`cascade.config.CASES_DIR`.

    Returns:
        Integer exit code (0 = pass, 1 = fail, 2 = no manifest, 3 = schema error).
    """
    root = cases_dir if cases_dir is not None else CASES_DIR
    case_dir = root / case_id
    manifest_path = case_dir / MANIFEST_FILENAME

    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Loading manifest:     [dim]{manifest_path}[/dim]"
    )

    if not manifest_path.exists():
        console.print(f"[red][x] Manifest not found: {manifest_path}[/red]")
        return 2

    try:
        with open(manifest_path, encoding="utf-8") as fh:
            raw: object = json.load(fh)
    except json.JSONDecodeError as exc:
        console.print(f"[red][x] Manifest JSON invalid: {exc}[/red]")
        return 3

    try:
        manifest_mod.validate_manifest_schema(raw)
    except ValueError as exc:
        console.print(f"[red][x] Manifest schema invalid: {exc}[/red]")
        return 3

    manifest: dict[str, object] = raw  # type: ignore[assignment]
    files: list[dict[str, str]] = manifest["files"]  # type: ignore[assignment]

    console.print(f"[#E8A0BF][*][/#E8A0BF] Recomputing hashes:   {len(files)} files")

    mismatches: list[dict[str, str]] = []
    missing: list[str] = []

    for entry in files:
        file_path = case_dir / entry["path"]
        if not file_path.exists():
            missing.append(entry["path"])
            continue
        actual = manifest_mod.sha256_file(file_path)
        if actual != entry["sha256"]:
            mismatches.append(
                {
                    "path": entry["path"],
                    "expected": entry["sha256"],
                    "actual": actual,
                }
            )

    # Files in the case folder that are not covered by the manifest
    manifest_paths: set[str] = {e["path"] for e in files} | {MANIFEST_FILENAME}
    extra: list[str] = []
    for path in case_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(case_dir).as_posix()
            if rel not in manifest_paths:
                extra.append(rel)

    # Re-derive master hash from the manifest's file list
    actual_master = manifest_mod.compute_master_hash(
        [
            manifest_mod.ManifestFile(path=f["path"], size_bytes=0, sha256=f["sha256"])
            for f in files
        ]
    )
    stored_master: str = manifest["master_hash"]  # type: ignore[assignment]
    master_ok = actual_master == stored_master

    # Verify audit log hash chain
    audit_path = case_dir / AUDIT_FILENAME
    chain_break = audit_mod.verify_audit_chain(audit_path)

    # Confirm the chain head recorded in the manifest matches the actual last entry.
    # A mismatch means the log was truncated or rebuilt after the manifest was sealed.
    stored_chain_head: str = manifest.get("audit_chain_head", "")  # type: ignore[assignment]
    actual_chain_head = audit_mod.read_chain_head(audit_path)
    chain_head_ok = stored_chain_head == actual_chain_head

    # --- Report ---
    for m in mismatches:
        console.print(f"[red][x] HASH MISMATCH:        {m['path']}[/red]")
        console.print(f"    expected:             [dim]{m['expected'][:12]}...[/dim]")
        console.print(f"    actual:               [dim]{m['actual'][:12]}...[/dim]")

    for p in missing:
        console.print(f"[red][x] MISSING FILE:         {p}[/red]")

    for e in sorted(extra):
        console.print(f"[yellow][!] EXTRA FILE:           {e}[/yellow]")

    if not master_ok:
        console.print(
            f"[red][x] MASTER HASH MISMATCH[/red]\n"
            f"    expected: [dim]{stored_master[:12]}...[/dim]\n"
            f"    actual:   [dim]{actual_master[:12]}...[/dim]"
        )

    if chain_break is not None:
        console.print(
            f"[red][x] AUDIT CHAIN BROKEN at entry {chain_break}[/red]"
        )

    if not chain_head_ok:
        console.print(
            f"[red][x] AUDIT CHAIN HEAD MISMATCH[/red]\n"
            f"    expected: [dim]{stored_chain_head[:12]}...[/dim]\n"
            f"    actual:   [dim]{actual_chain_head[:12]}...[/dim]"
        )

    any_failure = bool(
        mismatches or missing or extra or not master_ok
        or chain_break is not None or not chain_head_ok
    )

    if not any_failure:
        console.print("[green][+] All hashes match the manifest[/green]")
        console.print(
            "[green][+] Master hash verified: "
            f"[dim]{stored_master[:12]}...[/dim][/green]"
        )
        console.print("[green][+] Audit chain intact[/green]")
        console.print("[green][+] VERIFY PASS[/green]")
        return 0

    console.print("[red][x] VERIFY FAIL[/red]")
    if mismatches or missing:
        console.print(
            "[red][x] One or more artefacts have been modified or replaced.[/red]"
        )
    return 1
