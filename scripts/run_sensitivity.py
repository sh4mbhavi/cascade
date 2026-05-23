"""Sensitivity analysis for F5 (first-hour window) and F6 (engager count k).

Sweeps F5 window over [1800, 3600, 5400] seconds and F6 engager count over
[3, 5, 10] for both dataset variants (hybrid, independent). Re-extracts only
the varied feature; all other features are held at their primary values.

For each sweep point: calibrated RF + LOOCV (60-fold), AUC, 95% bootstrap CI
(10 000 resamples). Decision rule: primary value is "stable" if no sweep value
gives >0.02 AUC improvement and the primary AUC is within 0.02 of the best.

Output:
    cases/SIM-RESULTS-v0.5.0/sensitivity/sensitivity_report.json
    cases/SIM-RESULTS-v0.5.0/sensitivity/sensitivity_report.md

NOTE: The recommendation ("lock primary") is a *finding* — Sam ratifies the
lock per CLAUDE.md §15.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit
    these propagation patterns at the rate the simulation assumes. Real-world
    validation is explicit future work.
"""

from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut

# ---------------------------------------------------------------------------
# Bootstrap root onto sys.path
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cascade.config import (  # noqa: E402
    F6_SENTINEL,
    MASTER_SEED,
    SIMULATED_DATA_DIR,
)
from cascade.features import (  # noqa: E402
    _parse_utc,  # private helper, re-used to match exact behaviour
    extract_features,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    "account_age_days",
    "account_karma",
    "subreddit_coherence",
    "time_to_first_crosspost_s",
    "first_hour_comment_velocity",
    "network_distance_mean",
]

F5_WINDOWS: list[int] = [1800, 3600, 5400]
F6_KS: list[int] = [3, 5, 10]

# Primary values (locked per CLAUDE.md §3 / STATE.md)
F5_PRIMARY_WINDOW: int = 3600
F6_PRIMARY_K: int = 3

# Stability threshold
STABILITY_DELTA: float = 0.02

OUTPUT_DIR = PROJECT_ROOT / "cases" / "SIM-RESULTS-v0.5.0" / "sensitivity"

# ---------------------------------------------------------------------------
# Parameterised F5 (local copy — do NOT modify cascade/features.py)
# ---------------------------------------------------------------------------


def compute_f5_windowed(prop_data: dict[str, Any], window_seconds: int) -> float:
    """Count non-deleted/non-removed comments within ``window_seconds`` of post.

    Exact behaviour mirrors cascade/features.py:compute_f5, with window_seconds
    as an explicit parameter instead of reading the global WINDOW_SECONDS constant.

    Args:
        prop_data: Parsed propagation.json dict.
        window_seconds: Observation window in seconds.

    Returns:
        Comment count as float, or NaN if temporal_completeness=False.
    """
    if not prop_data.get("temporal_completeness", True):
        return float("nan")

    post_created = _parse_utc(str(prop_data["created_utc"]))
    count = 0
    for comment in prop_data.get("comments", []):
        c_time = _parse_utc(str(comment["created_utc"]))
        delta = (c_time - post_created).total_seconds()
        if delta < 0:
            continue
        if delta < float(window_seconds) and comment.get("status", "active") not in (
            "deleted",
            "removed",
        ):
            count += 1
    return float(count)


# ---------------------------------------------------------------------------
# Parameterised F6 (local copy — do NOT modify cascade/features.py)
# ---------------------------------------------------------------------------


def compute_f6_k(prop_data: dict[str, Any], k: int) -> tuple[float, bool]:
    """Compute F6 with engager count k instead of the locked k=3.

    Exact behaviour mirrors cascade/features.py:compute_f6, but uses k
    distinct non-OP commenters (sorted by created_utc) and computes mean
    pairwise shortest path over all C(k,2) pairs.

    Args:
        prop_data: Parsed propagation.json dict.
        k: Number of distinct engagers to consider (e.g. 3, 5, 10).

    Returns:
        Tuple of (mean distance, sentinel_triggered).
        Returns (999.0, True) if fewer than k distinct engagers exist.
    """
    if not prop_data.get("temporal_completeness", True):
        return float("nan"), False

    post_author = str(prop_data.get("author", ""))

    comments = sorted(
        prop_data.get("comments", []),
        key=lambda c: _parse_utc(str(c["created_utc"])),
    )

    distinct_authors: list[str] = []
    for comment in comments:
        author = str(comment["author"])
        if author != post_author and author not in distinct_authors:
            distinct_authors.append(author)
        if len(distinct_authors) == k:
            break

    if len(distinct_authors) < k:
        return float(F6_SENTINEL), True

    # Build co-engagement graph from propagation data (same as canonical impl)
    coe_data: dict[str, Any] = prop_data.get(
        "co_engagement_graph", {"nodes": [], "edges": []}
    )
    coe_graph: nx.Graph = nx.Graph()
    coe_graph.add_nodes_from(coe_data.get("nodes", []))
    for edge in coe_data.get("edges", []):
        if len(edge) >= 2:
            coe_graph.add_edge(str(edge[0]), str(edge[1]))

    pairs = list(combinations(distinct_authors, 2))  # C(k, 2) pairs

    distances: list[float] = []
    for a, b in pairs:
        if not coe_graph.has_node(a) or not coe_graph.has_node(b):
            distances.append(float(F6_SENTINEL))
            continue
        try:
            d = float(nx.shortest_path_length(coe_graph, a, b))
            distances.append(d)
        except nx.NetworkXNoPath:
            distances.append(float(F6_SENTINEL))

    mean_dist = float(np.mean(distances))
    return mean_dist, (mean_dist >= float(F6_SENTINEL))


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_base_features(
    variant_dir: Path,
) -> tuple[list[dict[str, float]], list[int], list[dict[str, Any]]]:
    """Load primary features and raw propagation data for all 60 cases.

    Args:
        variant_dir: Path to e.g. data/simulated/hybrid.

    Returns:
        Tuple of (feature_dicts, labels, prop_data_list).
        feature_dicts: list of dicts with all six feature values.
        labels: list of int (1=synthetic, 0=authentic).
        prop_data_list: raw propagation dicts, for re-extracting F5/F6.
    """
    manifest_path = variant_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    feature_dicts: list[dict[str, float]] = []
    labels: list[int] = []
    prop_data_list: list[dict[str, Any]] = []

    for case_entry in manifest["cases"]:
        case_id = case_entry["case_id"]
        label = 1 if case_entry["label"] == "synthetic" else 0
        prop_path = variant_dir / case_id / "propagation.json"
        prop = json.loads(prop_path.read_text())

        try:
            vals, _ = extract_features(prop, nx.DiGraph())
            feature_dicts.append({k: float(v) for k, v in vals.items()})
        except Exception as exc:
            print(f"  Warning: {case_id}: {exc}")
            feature_dicts.append({k: float("nan") for k in FEATURE_NAMES})

        labels.append(label)
        prop_data_list.append(prop)

    return feature_dicts, labels, prop_data_list


# ---------------------------------------------------------------------------
# Classifier: LOOCV AUC + bootstrap CI
# ---------------------------------------------------------------------------


def run_loocv_auc(
    x_mat: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_boot: int = 10000,
) -> tuple[float, float, float]:
    """LOOCV AUC with 95% bootstrap CI.

    Args:
        x_mat: Feature matrix (n_samples, n_features). NaN → median imputed.
        y: Binary labels array.
        seed: Random seed for RF and bootstrap.
        n_boot: Number of bootstrap resamples for CI.

    Returns:
        Tuple of (auc, ci_low, ci_high).
    """
    # Median imputation
    col_medians = np.nanmedian(x_mat, axis=0)
    x_imp = np.where(np.isnan(x_mat), col_medians, x_mat)

    loo = LeaveOneOut()
    oof_probs = np.zeros(len(y))

    for train_idx, test_idx in loo.split(x_imp):
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
        cal = CalibratedClassifierCV(rf, method="sigmoid", cv=3)
        cal.fit(x_imp[train_idx], y[train_idx])
        oof_probs[test_idx] = cal.predict_proba(x_imp[test_idx])[:, 1]

    auc = float(roc_auc_score(y, oof_probs))

    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    for _ in range(n_boot):
        idx = rng.choice(len(y), size=len(y), replace=True)
        try:
            boot_aucs.append(float(roc_auc_score(y[idx], oof_probs[idx])))
        except ValueError:
            pass

    ci_low = float(np.percentile(boot_aucs, 2.5))
    ci_high = float(np.percentile(boot_aucs, 97.5))
    return auc, ci_low, ci_high


# ---------------------------------------------------------------------------
# Sensitivity sweep helpers
# ---------------------------------------------------------------------------


def sweep_f5(
    base_features: list[dict[str, float]],
    labels: list[int],
    prop_data_list: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    """Sweep F5 window over F5_WINDOWS, holding other features at primary.

    Args:
        base_features: Full primary feature dicts (60 cases).
        labels: Binary labels.
        prop_data_list: Raw propagation data for F5 re-extraction.
        seed: Random seed.

    Returns:
        List of result dicts with keys: window_seconds, auc, ci_low, ci_high,
        n_features_changed, delta_vs_primary.
    """
    results: list[dict[str, Any]] = []
    primary_auc: float | None = None

    for window in F5_WINDOWS:
        # Replace F5 for this window, keep other 5 features at primary
        feat_rows: list[dict[str, float]] = []
        for i, base in enumerate(base_features):
            row = dict(base)
            row["first_hour_comment_velocity"] = compute_f5_windowed(
                prop_data_list[i], window
            )
            feat_rows.append(row)

        x_mat = np.array(
            [[r.get(f, float("nan")) for f in FEATURE_NAMES] for r in feat_rows]
        )
        y = np.array(labels)

        auc, ci_low, ci_high = run_loocv_auc(x_mat, y, seed)

        if window == F5_PRIMARY_WINDOW:
            primary_auc = auc

        results.append(
            {
                "window_seconds": window,
                "auc": round(auc, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "n_features_changed": 1,
                "delta_vs_primary": None,  # filled after primary is known
            }
        )
        print(
            f"    F5 window={window:5d}s  AUC={auc:.4f}  "
            f"95%CI=[{ci_low:.4f}, {ci_high:.4f}]"
        )

    # Fill deltas
    for r in results:
        if primary_auc is not None:
            r["delta_vs_primary"] = round(r["auc"] - primary_auc, 4)

    return results


def sweep_f6(
    base_features: list[dict[str, float]],
    labels: list[int],
    prop_data_list: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    """Sweep F6 engager count k over F6_KS, holding other features at primary.

    Args:
        base_features: Full primary feature dicts (60 cases).
        labels: Binary labels.
        prop_data_list: Raw propagation data for F6 re-extraction.
        seed: Random seed.

    Returns:
        List of result dicts with keys: k, auc, ci_low, ci_high,
        n_features_changed, delta_vs_primary.
    """
    results: list[dict[str, Any]] = []
    primary_auc: float | None = None

    for k in F6_KS:
        feat_rows: list[dict[str, float]] = []
        for i, base in enumerate(base_features):
            row = dict(base)
            dist, _sentinel = compute_f6_k(prop_data_list[i], k)
            row["network_distance_mean"] = dist
            feat_rows.append(row)

        x_mat = np.array(
            [[r.get(f, float("nan")) for f in FEATURE_NAMES] for r in feat_rows]
        )
        y = np.array(labels)

        auc, ci_low, ci_high = run_loocv_auc(x_mat, y, seed)

        if k == F6_PRIMARY_K:
            primary_auc = auc

        results.append(
            {
                "k": k,
                "auc": round(auc, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "n_features_changed": 1,
                "delta_vs_primary": None,
            }
        )
        print(
            f"    F6 k={k:2d}  AUC={auc:.4f}  "
            f"95%CI=[{ci_low:.4f}, {ci_high:.4f}]"
        )

    for r in results:
        if primary_auc is not None:
            r["delta_vs_primary"] = round(r["auc"] - primary_auc, 4)

    return results


# ---------------------------------------------------------------------------
# Stability decision
# ---------------------------------------------------------------------------


def assess_stability(
    f5_results: list[dict[str, Any]],
    f6_results: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Determine whether both primary values are stable.

    Decision rule (per task spec):
        Lock primary if:
        - No sweep value gives > 0.02 AUC improvement over primary, AND
        - Primary AUC is within 0.02 of the best AUC in the sweep.

    Args:
        f5_results: Sweep results for F5.
        f6_results: Sweep results for F6.

    Returns:
        Tuple of (is_stable: bool, reason: str).
    """
    flags: list[str] = []

    for dim_name, results, primary_key, primary_val in [
        ("F5", f5_results, "window_seconds", F5_PRIMARY_WINDOW),
        ("F6", f6_results, "k", F6_PRIMARY_K),
    ]:
        best_auc = max(r["auc"] for r in results)
        primary_entry = next(r for r in results if r[primary_key] == primary_val)
        primary_auc = primary_entry["auc"]
        delta_best = best_auc - primary_auc

        # Any sweep value gives >0.02 improvement vs primary
        if delta_best > STABILITY_DELTA:
            flags.append(
                f"{dim_name}: best AUC={best_auc:.4f} vs primary={primary_auc:.4f} "
                f"(delta={delta_best:.4f} > {STABILITY_DELTA})"
            )

    is_stable = len(flags) == 0
    reason = (
        "All sweep deltas within ±0.02 threshold." if is_stable else "; ".join(flags)
    )
    return is_stable, reason


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def build_markdown(
    report: dict[str, Any],
    runtime_s: float,
) -> str:
    """Build the sensitivity_report.md content.

    Args:
        report: Full JSON report dict.
        runtime_s: Total wall-clock runtime in seconds.

    Returns:
        Markdown string.
    """
    lines: list[str] = [
        "# CASCADE Sensitivity Analysis — F5 and F6",
        "",
        "> **Generated:** 2026-05-08  ",
        f"> **Runtime:** {runtime_s:.1f}s  ",
        "> **Seed:** 20260502  ",
        "> **Primary values:** F5 window=3600s, F6 k=3  ",
        "> **Stability threshold:** |delta AUC| ≤ 0.02",
        "",
        "## Results note",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is "
        "sound in principle. They do not demonstrate that real-world deepfakes "
        "exhibit these propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
        "## Decision rule",
        "",
        "The primary value is locked if:",
        "1. No sweep value gives > 0.02 AUC improvement over the primary, AND",
        "2. Primary AUC is within 0.02 of the best AUC in the sweep.",
        "",
        "The recommendation is a *finding* — Sam ratifies the lock per CLAUDE.md §15.",
        "",
    ]

    for variant in ("hybrid", "independent"):
        v = report[variant]
        stable_str = (
            "YES — primary values recommended for lock"
            if v["stable"]
            else "NO — flag for review"
        )
        lines += [
            f"## Variant: {variant}",
            "",
            f"**Stability:** {stable_str}",
            "",
            "**Recommended lock:** "
            f"F5 window={v['recommended_lock']['f5_window']}s, "
            f"F6 k={v['recommended_lock']['f6_k']}",
            "",
            "### F5 — First-hour comment velocity window",
            "",
            "| Window (s) | AUC | CI 95% low | CI 95% high | Delta vs primary |",
            "|---|---|---|---|---|",
        ]
        for row in v["f5"]:
            marker = (
                " **(primary)**" if row["window_seconds"] == F5_PRIMARY_WINDOW else ""
            )
            delta_str = (
                f"{row['delta_vs_primary']:+.4f}"
                if row["delta_vs_primary"] is not None
                else "—"
            )
            lines.append(
                f"| {row['window_seconds']}{marker} | {row['auc']:.4f} "
                f"| {row['ci_low']:.4f} | {row['ci_high']:.4f} | {delta_str} |"
            )

        lines += [
            "",
            "### F6 — Engager count k",
            "",
            "| k | AUC | CI 95% low | CI 95% high | Delta vs primary |",
            "|---|---|---|---|---|",
        ]
        for row in v["f6"]:
            marker = " **(primary)**" if row["k"] == F6_PRIMARY_K else ""
            delta_str = (
                f"{row['delta_vs_primary']:+.4f}"
                if row["delta_vs_primary"] is not None
                else "—"
            )
            lines.append(
                f"| {row['k']}{marker} | {row['auc']:.4f} "
                f"| {row['ci_low']:.4f} | {row['ci_high']:.4f} | {delta_str} |"
            )

        lines.append("")

    lines += [
        "## Overall stability summary",
        "",
        "| Variant | F5 stable | F6 stable | Overall stable |",
        "|---|---|---|---|",
    ]
    for variant in ("hybrid", "independent"):
        v = report[variant]
        f5_best = max(r["auc"] for r in v["f5"])
        f5_primary = next(
            r["auc"] for r in v["f5"] if r["window_seconds"] == F5_PRIMARY_WINDOW
        )
        f6_best = max(r["auc"] for r in v["f6"])
        f6_primary = next(r["auc"] for r in v["f6"] if r["k"] == F6_PRIMARY_K)
        f5_stable = (f5_best - f5_primary) <= STABILITY_DELTA
        f6_stable = (f6_best - f6_primary) <= STABILITY_DELTA
        lines.append(
            f"| {variant} | {'YES' if f5_stable else 'NO'} "
            f"| {'YES' if f6_stable else 'NO'} "
            f"| {'YES' if v['stable'] else 'NO'} |"
        )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run sensitivity analysis and write outputs."""
    t_start = time.monotonic()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {}

    for variant in ("hybrid", "independent"):
        print(f"\n{'='*60}")
        print(f"Variant: {variant}")
        print("=" * 60)

        variant_dir = SIMULATED_DATA_DIR / variant
        base_features, labels, prop_data_list = load_base_features(variant_dir)
        print(f"  Loaded {len(labels)} cases ({sum(labels)} synthetic)")

        print("\n  F5 window sweep:")
        f5_results = sweep_f5(base_features, labels, prop_data_list, MASTER_SEED)

        print("\n  F6 k sweep:")
        f6_results = sweep_f6(base_features, labels, prop_data_list, MASTER_SEED)

        is_stable, stability_reason = assess_stability(f5_results, f6_results)

        # Best values (ties broken by primary preference)
        f5_best_auc = max(r["auc"] for r in f5_results)
        f5_primary_auc = next(
            r["auc"] for r in f5_results if r["window_seconds"] == F5_PRIMARY_WINDOW
        )
        f5_lock = (
            F5_PRIMARY_WINDOW
            if (f5_best_auc - f5_primary_auc) <= STABILITY_DELTA
            else max(f5_results, key=lambda r: r["auc"])["window_seconds"]
        )

        f6_best_auc = max(r["auc"] for r in f6_results)
        f6_primary_auc = next(r["auc"] for r in f6_results if r["k"] == F6_PRIMARY_K)
        f6_lock = (
            F6_PRIMARY_K
            if (f6_best_auc - f6_primary_auc) <= STABILITY_DELTA
            else max(f6_results, key=lambda r: r["auc"])["k"]
        )

        report[variant] = {
            "f5": f5_results,
            "f6": f6_results,
            "stable": is_stable,
            "stability_reason": stability_reason,
            "recommended_lock": {
                "f5_window": f5_lock,
                "f6_k": f6_lock,
            },
        }

        print(f"\n  Stability: {'STABLE' if is_stable else 'UNSTABLE'}")
        print(f"  Reason: {stability_reason}")
        print(f"  Recommended lock: F5 window={f5_lock}s, F6 k={f6_lock}")

    runtime_s = time.monotonic() - t_start

    # Write JSON
    json_path = OUTPUT_DIR / "sensitivity_report.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(f"\n  JSON written: {json_path}")

    # Write Markdown
    md_content = build_markdown(report, runtime_s)
    md_path = OUTPUT_DIR / "sensitivity_report.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_content)
    print(f"  Markdown written: {md_path}")

    # Concise summary
    print(f"\n{'='*60}")
    print("SENSITIVITY ANALYSIS SUMMARY")
    print("=" * 60)
    hdr = f"{'Variant':<14} {'Dim':<6} {'w/k':<6} {'AUC':>7}  {'CI_low':>7}"
    print(hdr + f"  {'CI_high':>7}  {'Delta':>7}")
    print("-" * 60)
    for variant in ("hybrid", "independent"):
        v = report[variant]
        for row in v["f5"]:
            marker = "*" if row["window_seconds"] == F5_PRIMARY_WINDOW else " "
            delta_str = (
                f"{row['delta_vs_primary']:+.4f}"
                if row["delta_vs_primary"] is not None
                else "  —   "
            )
            print(
                f"{variant:<14} {marker}F5   {row['window_seconds']:<6}  "
                f"{row['auc']:.4f}   {row['ci_low']:.4f}   "
                f"{row['ci_high']:.4f}   {delta_str}"
            )
        for row in v["f6"]:
            marker = "*" if row["k"] == F6_PRIMARY_K else " "
            delta_str = (
                f"{row['delta_vs_primary']:+.4f}"
                if row["delta_vs_primary"] is not None
                else "  —   "
            )
            print(
                f"{variant:<14} {marker}F6   k={row['k']:<3}   "
                f"{row['auc']:.4f}   {row['ci_low']:.4f}   "
                f"{row['ci_high']:.4f}   {delta_str}"
            )
        stable_str = "LOCK PRIMARY" if v["stable"] else "FLAG — REVIEW"
        print(f"  → {variant}: {stable_str}")
    print("-" * 60)
    print(f"Total runtime: {runtime_s:.1f}s")
    print()
    both_stable = all(report[v]["stable"] for v in ("hybrid", "independent"))
    if both_stable:
        print(
            "RECOMMENDATION: Primary values (F5=3600s, F6 k=3) are STABLE "
            "across all sweep"
        )
        print("  dimensions and both dataset variants. Recommended for lock.")
        print("  Sam ratifies per CLAUDE.md §15 before final tagging.")
    else:
        print(
            "RECOMMENDATION: One or more sweep dimensions are UNSTABLE. "
            "Review flagged"
        )
        print("  items above before locking primary values.")


if __name__ == "__main__":
    main()
