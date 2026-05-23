"""Calibration ECE bin-count sensitivity sweep (OPEN_QUESTIONS.md §3a).

Reads the saved OOF probabilities + labels from
``cases/SIM-RESULTS-v0.5.0/calibration/calibration_report.json`` and
recomputes Expected Calibration Error at three bin counts (5, 10, 20)
for each (variant, method) cell.

Decision rule supplied to Sam for §15 ratification:
  - **Lock isotonic** if it wins on ECE across **all three** bin counts
    in **both** variants (consistent improvement, robust to bin choice).
  - **Lock sigmoid** if isotonic's apparent advantage **collapses or flips**
    at 5 or 20 bins (likely overfitting noise on n=60).

This script does not run any new training/LOOCV — it is a pure post-hoc
analysis of the already-saved OOF probabilities. Output:
  ``cases/SIM-RESULTS-v0.5.0/calibration/bin_sweep_report.md``
  ``cases/SIM-RESULTS-v0.5.0/calibration/bin_sweep.json``

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is
    sound in principle. They do not demonstrate that real-world deepfakes
    exhibit these propagation patterns at the rate the simulation assumes.
    Real-world validation is explicit future work.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CALIBRATION_DIR = PROJECT_ROOT / "cases" / "SIM-RESULTS-v0.5.0" / "calibration"
INPUT_JSON = CALIBRATION_DIR / "calibration_report.json"
OUTPUT_JSON = CALIBRATION_DIR / "bin_sweep.json"
OUTPUT_MD = CALIBRATION_DIR / "bin_sweep_report.md"

VARIANTS = ["hybrid", "independent"]
METHODS = ["sigmoid", "isotonic"]
BIN_COUNTS = [5, 10, 20]


def compute_ece(
    y_true: np.ndarray[Any, Any],
    probs: np.ndarray[Any, Any],
    n_bins: int,
) -> float:
    """Equal-frequency ECE — same algorithm as run_calibration.py."""
    n = len(y_true)
    sort_idx = np.argsort(probs)
    sorted_probs = probs[sort_idx]
    sorted_y = y_true[sort_idx]
    bin_indices = np.array_split(np.arange(n), n_bins)
    ece = 0.0
    for bin_idx in bin_indices:
        if len(bin_idx) == 0:
            continue
        mean_pred = float(np.mean(sorted_probs[bin_idx]))
        mean_obs = float(np.mean(sorted_y[bin_idx]))
        weight = len(bin_idx) / n
        ece += weight * abs(mean_pred - mean_obs)
    return float(ece)


def main() -> int:
    """Read saved OOF probs, compute ECE at multiple bin counts, write report."""
    if not INPUT_JSON.exists():
        print(f"ERROR: {INPUT_JSON} not found. Run scripts/run_calibration.py first.")
        return 1

    src = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    print(f"[*] Loaded calibration report from {INPUT_JSON}")
    print(f"    Generated: {src.get('generated_at_utc', '?')}")
    print(f"    Master seed: {src.get('master_seed', '?')}\n")

    rows: list[dict[str, float | str]] = []
    by_cell: dict[str, dict[str, dict[int, float]]] = {
        v: {m: {} for m in METHODS} for v in VARIANTS
    }

    for variant in VARIANTS:
        for method in METHODS:
            cell = src["results"][variant][method]
            probs = np.asarray(cell["oof_probs"], dtype=float)
            y = np.asarray(cell["y_labels"], dtype=int)
            for n_bins in BIN_COUNTS:
                ece = compute_ece(y, probs, n_bins)
                by_cell[variant][method][n_bins] = ece
                rows.append(
                    {
                        "variant": variant,
                        "method": method,
                        "n_bins": n_bins,
                        "ece": round(ece, 6),
                    }
                )

    # Decide isotonic-vs-sigmoid winner per (variant, n_bins) cell.
    cell_winners: dict[tuple[str, int], str] = {}
    for variant in VARIANTS:
        for n_bins in BIN_COUNTS:
            sig = by_cell[variant]["sigmoid"][n_bins]
            iso = by_cell[variant]["isotonic"][n_bins]
            cell_winners[(variant, n_bins)] = "isotonic" if iso < sig else "sigmoid"

    isotonic_consistent = all(w == "isotonic" for w in cell_winners.values())
    sigmoid_consistent = all(w == "sigmoid" for w in cell_winners.values())
    if isotonic_consistent:
        recommendation = (
            "Isotonic wins ECE across all three bin counts in both variants — "
            "the empirical advantage is robust to bin choice. The decision rule "
            "in OPEN_QUESTIONS §3a points to **lock isotonic** for v0.9.0; "
            "Sam ratifies under §15."
        )
        rule_match = "lock_isotonic"
    elif sigmoid_consistent:
        recommendation = (
            "Sigmoid wins ECE across all three bin counts in both variants — "
            "isotonic shows no consistent advantage. **Lock sigmoid** "
            "(retain v0.5.0-rc1 default); Sam ratifies under §15."
        )
        rule_match = "lock_sigmoid"
    else:
        recommendation = (
            "Mixed picture — isotonic's advantage flips or collapses at some "
            "bin counts. Per OPEN_QUESTIONS §3a's decision rule (gain must hold "
            "across 5/10/20), **lock sigmoid**: isotonic's 10-bin advantage is "
            "likely fitting noise on n=60. Sam ratifies under §15."
        )
        rule_match = "lock_sigmoid_mixed"

    summary = {
        "schema": "calibration_bin_sweep_v1",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_calibration_report": str(INPUT_JSON.relative_to(PROJECT_ROOT)),
        "source_master_seed": src.get("master_seed"),
        "bin_counts": BIN_COUNTS,
        "ece_by_cell": {
            v: {
                m: {str(k): round(by_cell[v][m][k], 6) for k in BIN_COUNTS}
                for m in METHODS
            }
            for v in VARIANTS
        },
        "winner_by_cell": {f"{v}_{n}": cell_winners[(v, n)] for (v, n) in cell_winners},
        "rule_match": rule_match,
        "recommendation": recommendation,
        "rows": rows,
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines: list[str] = [
        "# Calibration ECE bin-count sensitivity sweep",
        "",
        f"_Generated {summary['generated_at_utc']} from saved OOF probs in_ "
        f"`{summary['source_calibration_report']}`.",
        "",
        "Per OPEN_QUESTIONS.md §3a: ECE at multiple bin counts to verify whether "
        "isotonic's apparent advantage (at the default 10 bins) is robust or "
        "an artefact of bin choice on n=60.",
        "",
        "## ECE table",
        "",
        "| Variant | Method | ECE@5 | ECE@10 | ECE@20 |",
        "|---|---|---|---|---|",
    ]
    for variant in VARIANTS:
        for method in METHODS:
            md_lines.append(
                f"| {variant} | {method} | "
                f"{by_cell[variant][method][5]:.4f} | "
                f"{by_cell[variant][method][10]:.4f} | "
                f"{by_cell[variant][method][20]:.4f} |"
            )

    md_lines += [
        "",
        "## Per-cell winner (lower ECE = better calibration)",
        "",
        "| Variant | n_bins=5 | n_bins=10 | n_bins=20 |",
        "|---|---|---|---|",
    ]
    for variant in VARIANTS:
        md_lines.append(
            f"| {variant} | "
            f"{cell_winners[(variant, 5)]} | "
            f"{cell_winners[(variant, 10)]} | "
            f"{cell_winners[(variant, 20)]} |"
        )

    md_lines += [
        "",
        "## Δ-ECE (isotonic − sigmoid)",
        "",
        "Negative = isotonic better. Positive = sigmoid better.",
        "",
        "| Variant | Δ@5 | Δ@10 | Δ@20 |",
        "|---|---|---|---|",
    ]
    for variant in VARIANTS:
        deltas = [
            by_cell[variant]["isotonic"][n] - by_cell[variant]["sigmoid"][n]
            for n in BIN_COUNTS
        ]
        md_lines.append(
            f"| {variant} | {deltas[0]:+.4f} | {deltas[1]:+.4f} | {deltas[2]:+.4f} |"
        )

    md_lines += [
        "",
        "## Empirical recommendation (not the lock)",
        "",
        recommendation,
        "",
        "**Decision rule (from OPEN_QUESTIONS §3a):**",
        "",
        "> If isotonic still wins across all three bin counts, lock isotonic. "
        "If gains collapse at 5 or 20 bins, lock sigmoid.",
        "",
        f"**Rule match:** `{rule_match}`",
        "",
        "Lock decision is Sam's per CLAUDE.md §15. This script provides the "
        "empirical evidence only.",
        "",
        "---",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology "
        "is sound in principle. They do not demonstrate that real-world "
        "deepfakes exhibit these propagation patterns at the rate the "
        "simulation assumes. Real-world validation is explicit future work.",
        "",
    ]
    OUTPUT_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print("=" * 65)
    print("CALIBRATION BIN-SWEEP SUMMARY")
    print("=" * 65)
    print(f"\n{'Variant':<14} {'Method':<10} {'ECE@5':>8} {'ECE@10':>8} {'ECE@20':>8}")
    print("-" * 50)
    for variant in VARIANTS:
        for method in METHODS:
            print(
                f"{variant:<14} {method:<10} "
                f"{by_cell[variant][method][5]:>8.4f} "
                f"{by_cell[variant][method][10]:>8.4f} "
                f"{by_cell[variant][method][20]:>8.4f}"
            )
    print("\nPer-cell winners:")
    for variant in VARIANTS:
        for n in BIN_COUNTS:
            print(f"  {variant} @ {n} bins → {cell_winners[(variant, n)]}")
    print(f"\nRule match: {rule_match}")
    print(f"\n[+] {OUTPUT_JSON}")
    print(f"[+] {OUTPUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
