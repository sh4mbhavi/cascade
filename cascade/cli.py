"""Entry point: argument parsing, banner, and pipeline orchestration."""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import sys
import time
from pathlib import Path

import pyfiglet
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from cascade import audit as audit_mod
from cascade import manifest as manifest_mod
from cascade.collect import run_collect
from cascade.config import CASES_DIR, DEFAULT_SEED, TERMINAL_WIDTH, VERSION
from cascade.features import run_features
from cascade.graph import run_graph
from cascade.ingest import run_ingest
from cascade.report import pre_render_artefacts, run_report
from cascade.scoring import run_scoring
from cascade.verify import run_verify

console = Console()

_DOCS_COLLECT_URL = "https://github.com/sh4mbhavi/cascade/blob/main/docs/COLLECT.md"


def _print_help_menu() -> None:
    """Print the CASCADE command menu when no subcommand is given."""
    try:
        banner = pyfiglet.figlet_format("CASCADE", font="bloody")
    except pyfiglet.FontNotFound:
        try:
            banner = pyfiglet.figlet_format("CASCADE", font="standard")
        except pyfiglet.FontNotFound:
            banner = "CASCADE"
    console.print(banner, style="bold #E8A0BF")

    console.print(
        Panel(
            f"[bold]v{VERSION}[/bold]  —  "
            "[bold]C[/bold]ontextual [bold]A[/bold]nalysis of"
            " [bold]S[/bold]pread for [bold]C[/bold]ontent"
            " [bold]A[/bold]uthenticity [bold]D[/bold]etection"
            " and [bold]E[/bold]valuation",
            border_style="#E8A0BF",
            padding=(0, 2),
        )
    )
    console.print()

    # Commands table
    cmd_table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    cmd_table.add_column("Command", style="#E8A0BF", no_wrap=True)
    cmd_table.add_column("What it does")
    cmd_table.add_row(
        "cascade collect",
        "Automatically fetch propagation data from a Reddit URL",
    )
    cmd_table.add_row(
        "cascade analyse",
        "Run the full 5-stage forensic analysis pipeline",
    )
    cmd_table.add_row(
        "cascade verify",
        "Verify a completed case's chain-of-custody integrity",
    )
    console.print("[bold]COMMANDS[/bold]")
    console.print(cmd_table)
    console.print()

    # Quick start
    console.print("[bold]QUICK START[/bold]")
    console.print()
    console.print(
        "  [bold]Option A — Automatic[/bold]  (you only need a Reddit URL + media file)"
    )
    console.print(
        "    [#E8A0BF]cascade collect[/#E8A0BF]"
        ' --url "https://reddit.com/r/.../comments/.../"'
        " --media ./image.png --case MY-CASE"
    )
    console.print("    [#E8A0BF]cascade analyse[/#E8A0BF] --case MY-CASE --seed 42")
    console.print()
    console.print("  [bold]Option B — Manual[/bold]  (build your own propagation.json)")
    console.print(
        f"    Collection guide: [link={_DOCS_COLLECT_URL}]{_DOCS_COLLECT_URL}[/link]"
    )
    console.print("    [#E8A0BF]cascade analyse[/#E8A0BF] --case MY-CASE --seed 42")
    console.print()
    console.print("  Verify chain of custody after analysis:")
    console.print("    [#E8A0BF]cascade verify[/#E8A0BF] --case MY-CASE")
    console.print()
    console.rule(style="dim")
    console.print(
        "  Run  [#E8A0BF]cascade <command> --help[/#E8A0BF]"
        "  for full options on any command.",
        style="dim",
    )
    console.print()


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


def _print_banner(case_id: str, seed: int) -> None:
    """Print the pyfiglet ASCII banner and run header."""
    try:
        banner = pyfiglet.figlet_format("CASCADE", font="bloody")
    except pyfiglet.FontNotFound:
        banner = pyfiglet.figlet_format("CASCADE", font="standard")
    console.print(banner)
    console.print("Contextual Analysis of Spread for Content Authenticity Detection")
    console.print("and Evaluation")
    console.print(f"   v{VERSION} | Forensic propagation analysis for social media")
    console.rule(style="dim")
    console.print()
    ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    console.print(f"[#E8A0BF][*][/#E8A0BF] Case ID:    {case_id}")
    console.print(f"[#E8A0BF][*][/#E8A0BF] Analyst:    {getpass.getuser()}")
    console.print(f"[#E8A0BF][*][/#E8A0BF] Timestamp:  {ts}")
    console.print(f"[#E8A0BF][*][/#E8A0BF] Seed:       {seed}")
    console.print()


def _read_session_start_ts(audit_path: Path) -> str:
    """Read the ``ts`` field from the first ``session.start`` audit entry.

    Used to populate the cover-page run timestamp in the PDF so the timestamp
    is reproducible (it comes from the audit log, not from datetime.now() at
    PDF-render time).

    Args:
        audit_path: Path to ``audit.jsonl``.

    Returns:
        ISO 8601 timestamp string from the ``session.start`` entry, or empty
        string if the entry is not found.
    """
    if not audit_path.exists():
        return ""
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry: dict[str, object] = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("event") == "session.start":
            ts = entry.get("ts")
            return str(ts) if ts is not None else ""
    return ""


def cmd_analyse(args: argparse.Namespace) -> int:
    """Execute the full five-stage analysis pipeline.

    Pipeline order (Decision 4 — CLI flow change):
        1–4. Ingest → graph → features → score  (unchanged)
        5a.  Render graph_render.png (must happen before master hash so the
             file is included in the pre-PDF manifest).
        5b.  Read session.start ts from audit.jsonl for cover-page timestamp.
        5c.  Compute pre-PDF master hash from input/* + artefacts/*.
        5d.  Run run_report with master_hash, analyst, run_ts, and file list.
        5e.  Write manifest.write + session.end audit entries.
        5f.  Build full manifest (includes report.pdf + audit.jsonl SHA-256s;
             master_hash value unchanged because Z'-extended excludes those).
        5g.  Write manifest.json.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 = success, 1 = failure).
    """
    case_id: str = args.case
    seed: int = args.seed
    input_dir: Path = Path(args.input) if args.input else CASES_DIR / case_id / "input"

    _print_banner(case_id, seed)

    case_dir = CASES_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "artefacts").mkdir(exist_ok=True)
    audit_path = case_dir / "audit.jsonl"

    analyst = getpass.getuser()

    # session.start
    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="session",
            event="session.start",
            operation="analysis session started",
            inputs=[str(input_dir)],
            outputs=[],
            seed=seed,
        ),
    )

    t_total = time.monotonic()

    try:
        # Stages 1–4
        ingest_result = run_ingest(  # noqa: F841
            case_dir, case_id, audit_path, seed, input_dir=input_dir
        )
        graph_result = run_graph(
            case_dir, case_id, audit_path, seed, input_dir=input_dir
        )
        feature_result = run_features(
            case_dir,
            case_id,
            audit_path,
            seed,
            graph=graph_result["graph"],
            input_dir=input_dir,
        )
        score_result = run_scoring(  # noqa: F841
            case_dir, case_id, audit_path, seed, features=feature_result["features"]
        )

        # Stage 5a: pre-render graph_render.png and importance_chart.png
        # BEFORE master hash computation so all artefacts are bound.
        console.print(
            "[#E8A0BF][*][/#E8A0BF] Pre-rendering artefacts: graph, importance chart..."
        )
        pre_render_artefacts(case_dir, seed)

        # Stage 5b: read run_ts from audit.jsonl session.start entry
        run_ts = _read_session_start_ts(audit_path)

        # Stage 5c: compute pre-PDF master hash
        console.print("[#E8A0BF][*][/#E8A0BF] Computing master hash: ...")
        master_hash, pre_pdf_files = manifest_mod.compute_pre_pdf_master_hash(case_dir)

        # Stage 5d: run_report with master_hash embedded in PDF
        run_report(
            case_dir,
            case_id,
            audit_path,
            seed,
            master_hash=master_hash,
            analyst=analyst,
            run_ts=run_ts,
            manifest_files=[
                {
                    "path": f["path"],
                    "size_bytes": f["size_bytes"],
                    "sha256": f["sha256"],
                }
                for f in pre_pdf_files
            ],
        )

    except Exception as exc:
        audit_mod.write_entry(
            audit_path,
            audit_mod.make_entry(
                case_id=case_id,
                stage="session",
                event="session.error",
                operation=f"pipeline failed: {type(exc).__name__}: {exc}",
                inputs=[],
                outputs=[],
                seed=seed,
            ),
        )
        console.print(f"[red][x] Pipeline failed: {exc}[/red]")
        return 1

    # Stage 5e: manifest.write + session.end audit entries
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

    # Stage 5f–5g: build full manifest (includes report.pdf + audit.jsonl).
    # master_hash value is UNCHANGED because Z'-extended semantics exclude
    # report.pdf, manifest.json, and audit.jsonl from the canonical string.
    console.print("[#E8A0BF][*][/#E8A0BF] Hashing artefacts:    ...")
    manifest = manifest_mod.build_manifest(case_id, case_dir)

    # Confirm the master hash is stable (sanity check — should always match)
    assert manifest["master_hash"] == master_hash, (
        f"Master hash changed after PDF render! "
        f"pre={master_hash[:12]} post={manifest['master_hash'][:12]}"
    )

    manifest_path = manifest_mod.write_manifest(manifest, case_dir)

    console.print(
        f"[green][+][/green] Manifest written:     [dim]{manifest_path.name}[/dim]"
    )
    console.print(f"[magenta][+] MASTER HASH:   {master_hash}[/magenta]")

    elapsed_total = time.monotonic() - t_total
    console.print()
    console.print(_rule("─── ANALYSIS COMPLETE "))
    console.print(f"[green][+][/green] Case folder:    [dim]{case_dir}/[/dim]")
    console.print(
        f"[green][+][/green] Report:         [dim]{case_dir / 'report.pdf'}[/dim]"
    )
    console.print(f"[green][+][/green] Run time:       {elapsed_total:.2f}s")
    console.print(f"[green][+][/green] Verify with:    cascade verify --case {case_id}")

    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    """Run the collect subcommand: fetch propagation data from a Reddit URL.

    Args:
        args: Parsed CLI arguments (``url``, ``case``, ``media``).

    Returns:
        Exit code (0 = success, 1 = failure).
    """
    import urllib.error

    case_id: str = args.case
    url: str = args.url
    media_src: Path | None = Path(args.media) if args.media else None
    case_dir = CASES_DIR / case_id

    try:
        run_collect(case_dir, case_id, url, media_src)
    except ValueError as exc:
        console.print(f"[red][x] Invalid URL: {exc}[/red]")
        return 1
    except FileNotFoundError as exc:
        console.print(f"[red][x] {exc}[/red]")
        return 1
    except urllib.error.HTTPError as exc:
        console.print(f"[red][x] Reddit API error {exc.code}: {exc.reason}[/red]")
        if exc.code == 403:
            console.print(
                "[yellow]    The post may be in a private subreddit, "
                "or the account may be suspended.[/yellow]"
            )
        return 1
    except urllib.error.URLError as exc:
        console.print(f"[red][x] Network error: {exc.reason}[/red]")
        return 1

    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Run the verify subcommand.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code from :func:`cascade.verify.run_verify`.
    """
    return run_verify(args.case)


def main() -> None:
    """Parse arguments and dispatch to the appropriate subcommand."""
    parser = argparse.ArgumentParser(
        prog="cascade",
        description="Forensic propagation analyser for suspected deepfake content.",
        add_help=True,
    )
    sub = parser.add_subparsers(dest="command", required=False)

    # --- collect ---
    p_collect = sub.add_parser(
        "collect",
        help="Automatically fetch propagation data from a Reddit URL.",
    )
    p_collect.add_argument(
        "--url",
        required=True,
        help="Reddit post URL (https://www.reddit.com/r/.../comments/.../).",
    )
    p_collect.add_argument(
        "--case",
        required=True,
        help="Case identifier (e.g. CASE-20260419-143022).",
    )
    p_collect.add_argument(
        "--media",
        default=None,
        help=(
            "Path to the media file to copy into the case input folder. "
            "If omitted, add the file manually before running cascade analyse."
        ),
    )

    # --- analyse ---
    p_analyse = sub.add_parser("analyse", help="Run the full analysis pipeline.")
    p_analyse.add_argument(
        "--case",
        required=True,
        help="Case identifier (e.g. CASE-20260419-143022).",
    )
    p_analyse.add_argument(
        "--input",
        default=None,
        help=(
            "Path to input directory containing media.png and propagation.json. "
            "Defaults to cases/<case-id>/input/."
        ),
    )
    p_analyse.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )

    # --- verify ---
    p_verify = sub.add_parser("verify", help="Verify a case folder's hash manifest.")
    p_verify.add_argument(
        "--case",
        required=True,
        help="Case identifier to verify.",
    )

    args = parser.parse_args()

    if args.command is None:
        _print_help_menu()
        sys.exit(0)
    elif args.command == "collect":
        sys.exit(cmd_collect(args))
    elif args.command == "analyse":
        sys.exit(cmd_analyse(args))
    elif args.command == "verify":
        sys.exit(cmd_verify(args))
