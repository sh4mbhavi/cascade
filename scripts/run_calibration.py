"""Calibration evidence script for sigmoid (Platt) vs isotonic comparison.

Produces reliability diagrams and calibration metrics (Brier score, ECE) for
both dataset variants (hybrid and independent) and both calibration methods.

Outputs are written to:
    cases/SIM-RESULTS-v0.5.0/calibration/

Per OPEN_QUESTIONS.md §4: this script's output informs the deferred calibration
method lock (sigmoid vs isotonic). The lock itself is Sam's decision per
CLAUDE.md §15 — this script provides the empirical evidence only.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (must come after matplotlib.use)
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneOut  # noqa: E402

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cascade.config import MASTER_SEED, SIMULATED_DATA_DIR  # noqa: E402
from cascade.features import extract_features  # noqa: E402
from cascade.scoring import FEATURE_NAMES  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VARIANTS: list[str] = ["hybrid", "independent"]
METHODS: list[str] = ["sigmoid", "isotonic"]
N_BOOTSTRAP: int = 10_000
ECE_N_BINS: int = 10
OUTPUT_DIR: Path = PROJECT_ROOT / "cases" / "SIM-RESULTS-v0.5.0" / "calibration"
TRAINING_REPORT_PATH: Path = (
    PROJECT_ROOT / "cases" / "SIM-RESULTS-v0.5.0" / "training" / "training_report.json"
)
SEED: int = MASTER_SEED  # 20260502

SIMULATED_DATA_CAVEAT: str = (
    "Results on simulated data demonstrate that the CASCADE methodology is sound "
    "in principle. They do not demonstrate that real-world deepfakes exhibit these "
    "propagation patterns at the rate the simulation assumes. Real-world validation "
    "is explicit future work."
)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_dataset(variant: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load feature matrix and labels for a simulator variant.

    Reads dataset_manifest.json, iterates cases, extracts features via
    extract_features(). Applies median imputation for NaN (sentinels are
    real values per CFC-5, not NaN).

    Args:
        variant: ``"hybrid"`` or ``"independent"``.

    Returns:
        Tuple of (X, y, case_ids) where X is the (60, 6) imputed feature
        matrix, y is the binary label array (1=synthetic, 0=authentic), and
        case_ids is the list of case identifier strings.
    """
    variant_dir = SIMULATED_DATA_DIR / variant
    manifest_path = variant_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    all_features: list[dict[str, float]] = []
    labels: list[int] = []
    case_ids: list[str] = []

    for case_entry in manifest["cases"]:
        case_id = case_entry["case_id"]
        label = 1 if case_entry["label"] == "synthetic" else 0
        prop_path = variant_dir / case_id / "propagation.json"
        prop = json.loads(prop_path.read_text(encoding="utf-8"))
        try:
            vals, _ = extract_features(prop, nx.DiGraph())
            all_features.append({k: float(v) for k, v in vals.items()})
        except Exception as exc:
            print(f"  [!] {case_id}: {exc}")
            all_features.append({k: float("nan") for k in FEATURE_NAMES})
        labels.append(label)
        case_ids.append(case_id)

    df = pd.DataFrame(all_features, columns=FEATURE_NAMES)
    x_raw = df[FEATURE_NAMES].values.astype(float)
    col_medians = np.nanmedian(x_raw, axis=0)
    x_mat = np.where(np.isnan(x_raw), col_medians, x_raw)
    y = np.array(labels, dtype=int)
    return x_mat, y, case_ids


# ---------------------------------------------------------------------------
# LOOCV out-of-fold probabilities
# ---------------------------------------------------------------------------


def compute_oof_probs(
    x_mat: np.ndarray,
    y: np.ndarray,
    seed: int,
    method: str,
) -> np.ndarray:
    """Run LOOCV to produce out-of-fold predicted probabilities P(synthetic).

    Mirrors the hyperparameters in cascade.scoring.train_classifier, with
    ``method`` swapped to allow sigmoid vs isotonic comparison.

    Per-fold: train RandomForestClassifier(n_estimators=100, random_state=seed)
    wrapped in CalibratedClassifierCV(method=method, cv=3).

    Note on isotonic with cv=3 and n=59 training samples: isotonic calibration
    is known to overfit more than sigmoid on small calibration sets; this is
    the calibration set per LOOCV fold (59 training / 3 cv sub-folds ≈ 39-20
    split). The Brier / ECE results will reflect this honestly.

    Args:
        x_mat: Imputed feature matrix, shape (n_samples, n_features).
        y: Binary label array (1=synthetic, 0=authentic).
        seed: Random seed for the RF estimator.
        method: Calibration method — ``"sigmoid"`` or ``"isotonic"``.

    Returns:
        Array of shape (n_samples,) with P(synthetic) values.
    """
    loo = LeaveOneOut()
    oof_probs = np.zeros(len(y))
    for train_idx, test_idx in loo.split(x_mat):
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
        cal = CalibratedClassifierCV(rf, method=method, cv=3)
        cal.fit(x_mat[train_idx], y[train_idx])
        oof_probs[test_idx] = cal.predict_proba(x_mat[test_idx])[:, 1]
    return oof_probs


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error using equal-frequency (equal-mass) bins.

    Sorts samples by predicted probability, splits into n_bins equal-size
    groups (deciles when n_bins=10). For each bin, computes mean predicted
    probability and observed positive rate. ECE is the weighted mean absolute
    difference, weighted by bin size.

    Equal-frequency bins are preferred over equal-width for small datasets:
    they guarantee at least floor(n / n_bins) samples per bin, preventing
    empty bins that can distort ECE in sparse probability regions.

    Args:
        y_true: Binary label array (0 or 1).
        probs: Predicted probability of positive class.
        n_bins: Number of equal-frequency bins (default 10 = deciles).

    Returns:
        Tuple of (ece_scalar, bin_stats_list). bin_stats_list contains one
        dict per bin with keys: mean_pred, mean_obs, n, weight.
    """
    n = len(y_true)
    # Sort by predicted probability
    sort_idx = np.argsort(probs)
    sorted_probs = probs[sort_idx]
    sorted_y = y_true[sort_idx]

    # Split into equal-frequency bins
    bin_indices = np.array_split(np.arange(n), n_bins)

    ece_accum = 0.0
    bin_stats: list[dict[str, float]] = []

    for bin_idx in bin_indices:
        if len(bin_idx) == 0:
            continue
        bin_probs = sorted_probs[bin_idx]
        bin_y = sorted_y[bin_idx]
        mean_pred = float(np.mean(bin_probs))
        mean_obs = float(np.mean(bin_y))
        weight = len(bin_idx) / n
        ece_accum += weight * abs(mean_pred - mean_obs)
        bin_stats.append(
            {
                "mean_pred": mean_pred,
                "mean_obs": mean_obs,
                "n": float(len(bin_idx)),
                "weight": weight,
            }
        )

    return float(ece_accum), bin_stats


# ---------------------------------------------------------------------------
# Bootstrap AUC CI helper
# ---------------------------------------------------------------------------


def bootstrap_auc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI on AUC-ROC via 10,000 resamples.

    Mirrors the bootstrap helper in cascade.scoring.train_classifier.

    Args:
        y_true: Binary label array.
        probs: Predicted probability of positive class.
        n_resamples: Number of bootstrap resamples (10,000 recommended).
        seed: Random seed.

    Returns:
        Tuple of (auc_point, ci_low, ci_high).
    """
    auc_point = float(roc_auc_score(y_true, probs))
    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    for _ in range(n_resamples):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        try:
            boot_aucs.append(float(roc_auc_score(y_true[idx], probs[idx])))
        except ValueError:
            pass
    ci_low = float(np.percentile(boot_aucs, 2.5))
    ci_high = float(np.percentile(boot_aucs, 97.5))
    return auc_point, ci_low, ci_high


# ---------------------------------------------------------------------------
# AUC gap CI helper (sigmoid vs isotonic)
# ---------------------------------------------------------------------------


def bootstrap_auc_gap_ci(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI on AUC gap (AUC_b - AUC_a).

    Used to compare sigmoid vs isotonic AUC within a variant.

    Args:
        y_true: Binary label array.
        probs_a: Predicted probabilities from method A (sigmoid).
        probs_b: Predicted probabilities from method B (isotonic).
        n_resamples: Number of bootstrap resamples.
        seed: Random seed.

    Returns:
        Tuple of (gap_point, gap_ci_low, gap_ci_high).
    """
    auc_a = float(roc_auc_score(y_true, probs_a))
    auc_b = float(roc_auc_score(y_true, probs_b))
    gap_point = auc_b - auc_a

    rng = np.random.default_rng(seed)
    boot_gaps: list[float] = []
    for _ in range(n_resamples):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        try:
            ba = float(roc_auc_score(y_true[idx], probs_a[idx]))
            bb = float(roc_auc_score(y_true[idx], probs_b[idx]))
            boot_gaps.append(bb - ba)
        except ValueError:
            pass

    ci_low = float(np.percentile(boot_gaps, 2.5))
    ci_high = float(np.percentile(boot_gaps, 97.5))
    return gap_point, ci_low, ci_high


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------


def plot_reliability_diagram(
    bin_stats: list[dict[str, float]],
    variant: str,
    method: str,
    auc: float,
    brier: float,
    ece: float,
    out_path: Path,
) -> None:
    """Plot and save a reliability (calibration) diagram.

    X-axis: mean predicted probability per equal-frequency bin.
    Y-axis: observed positive rate per bin.
    Diagonal: perfect calibration reference (y = x).
    Dot size proportional to bin weight.

    Args:
        bin_stats: List of per-bin dicts from compute_ece().
        variant: Dataset variant name (for title/labels).
        method: Calibration method name (for title/labels).
        auc: LOOCV AUC-ROC (for annotation).
        brier: Brier score (for annotation).
        ece: ECE value (for annotation).
        out_path: Destination file path (.png).
    """
    rng = np.random.default_rng(SEED)
    _ = rng  # Ensure deterministic state is set; plot itself has no randomness

    mean_preds = [b["mean_pred"] for b in bin_stats]
    mean_obs = [b["mean_obs"] for b in bin_stats]
    weights = [b["weight"] for b in bin_stats]
    dot_sizes = [w * 1500 for w in weights]  # scale dots for visibility

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration", zorder=1)

    # Calibration curve
    ax.scatter(
        mean_preds,
        mean_obs,
        s=dot_sizes,
        color="#2166ac",
        alpha=0.75,
        zorder=2,
        label="Reliability (bins)",
    )
    ax.plot(
        mean_preds,
        mean_obs,
        color="#2166ac",
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Mean predicted P(synthetic)", fontsize=11)
    ax.set_ylabel("Observed fraction synthetic", fontsize=11)
    ax.set_title(
        f"Reliability diagram\n{variant} / {method}",
        fontsize=12,
        fontweight="bold",
    )

    annotation = f"AUC={auc:.4f}  Brier={brier:.4f}  ECE={ece:.4f}"
    ax.text(
        0.02,
        0.97,
        annotation,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )

    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-variant, per-method computation
# ---------------------------------------------------------------------------


def run_variant_method(
    variant: str,
    method: str,
    x_mat: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    """Run LOOCV + calibration metrics for one (variant, method) cell.

    Computes OOF probabilities from LOOCV, then:
    - Brier score
    - ECE (10 equal-frequency bins)
    - AUC + bootstrap 95% CI (10,000 resamples)
    - Reliability diagram

    Args:
        variant: Dataset variant name.
        method: Calibration method (``"sigmoid"`` or ``"isotonic"``).
        x_mat: Imputed feature matrix.
        y: Binary label array.

    Returns:
        Dict with keys: variant, method, auc, ci_low, ci_high, brier, ece,
        bin_stats, png_path (relative to OUTPUT_DIR).
    """
    print(f"  [*] LOOCV ({method})...", end="", flush=True)
    t0 = time.monotonic()
    oof_probs = compute_oof_probs(x_mat, y, seed=SEED, method=method)
    elapsed = time.monotonic() - t0
    print(f" done ({elapsed:.1f}s)")

    auc, ci_low, ci_high = bootstrap_auc_ci(y, oof_probs, N_BOOTSTRAP, SEED)
    brier = float(brier_score_loss(y, oof_probs))
    ece, bin_stats = compute_ece(y, oof_probs, ECE_N_BINS)

    png_name = f"{variant}_{method}_reliability.png"
    png_path = OUTPUT_DIR / png_name
    plot_reliability_diagram(bin_stats, variant, method, auc, brier, ece, png_path)

    return {
        "variant": variant,
        "method": method,
        "auc": round(auc, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "brier": round(brier, 6),
        "ece": round(ece, 6),
        "bin_stats": bin_stats,
        "oof_probs": [float(p) for p in oof_probs],
        "y_labels": [int(v) for v in y],
        "png_path": png_name,
    }


# ---------------------------------------------------------------------------
# Per-variant gap analysis
# ---------------------------------------------------------------------------


def compute_variant_gap(
    result_sigmoid: dict[str, Any],
    result_isotonic: dict[str, Any],
    y: np.ndarray,
) -> dict[str, Any]:
    """Compute AUC gap (isotonic - sigmoid) with 95% bootstrap CI.

    Args:
        result_sigmoid: Output dict from run_variant_method for sigmoid.
        result_isotonic: Output dict from run_variant_method for isotonic.
        y: Binary label array.

    Returns:
        Dict with gap, ci_low, ci_high, ci_overlaps_zero.
    """
    probs_sig = np.array(result_sigmoid["oof_probs"])
    probs_iso = np.array(result_isotonic["oof_probs"])
    gap, ci_low, ci_high = bootstrap_auc_gap_ci(
        y, probs_sig, probs_iso, N_BOOTSTRAP, SEED
    )
    ci_overlaps_zero = ci_low <= 0.0 <= ci_high
    return {
        "gap_isotonic_minus_sigmoid": round(gap, 6),
        "gap_ci_low": round(ci_low, 6),
        "gap_ci_high": round(ci_high, 6),
        "ci_overlaps_zero": bool(ci_overlaps_zero),
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def build_markdown_report(
    results: dict[str, dict[str, dict[str, Any]]],
    gaps: dict[str, dict[str, Any]],
    generated_at: str,
) -> str:
    """Build the calibration_report.md content.

    Args:
        results: Nested dict keyed by variant -> method -> result dict.
        gaps: Dict keyed by variant -> gap analysis dict.
        generated_at: UTC timestamp string for the header.

    Returns:
        Full markdown string.
    """
    lines: list[str] = [
        "# CASCADE — Calibration Evidence Report",
        "",
        f"> **Generated:** {generated_at}",
        f"> **Seed:** {SEED}",
        f"> **Bootstrap resamples:** {N_BOOTSTRAP:,}",
        f"> **ECE bins:** {ECE_N_BINS} (equal-frequency / equal-mass)",
        "> **Purpose:** Empirical evidence for sigmoid vs isotonic calibration method "
        "lock (deferred to Phase 3 per OPEN_QUESTIONS.md §4 and STATE.md §Methodology "
        "locks). Lock decision is Sam's per CLAUDE.md §15.",
        "",
        "---",
        "",
        "## Summary Table",
        "",
        "| Variant | Method | AUC-ROC (LOOCV) | 95% CI | Brier | ECE |",
        "|---------|--------|----------------|--------|-------|-----|",
    ]

    for variant in VARIANTS:
        for method in METHODS:
            r = results[variant][method]
            lines.append(
                f"| {variant} | {method} | {r['auc']:.4f} "
                f"| [{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                f"| {r['brier']:.4f} | {r['ece']:.4f} |"
            )

    lines += [
        "",
        "**Lower Brier and lower ECE = better calibration.**",
        "AUC-ROC measures discrimination (not calibration) — "
        "included for completeness.",
        "",
        "---",
        "",
        "## Reliability Diagrams",
        "",
        "Each dot represents one equal-frequency bin (decile). "
        "Dot size is proportional to bin weight. "
        "The dashed diagonal is perfect calibration.",
        "",
    ]

    for variant in VARIANTS:
        for method in METHODS:
            r = results[variant][method]
            lines += [
                f"### {variant} / {method}",
                "",
                f"![{variant} {method} reliability]({r['png_path']})",
                "",
                f"AUC={r['auc']:.4f}, Brier={r['brier']:.4f}, ECE={r['ece']:.4f}  ",
                f"95% CI: [{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
                "",
            ]

    lines += [
        "---",
        "",
        "## Sigmoid vs Isotonic Comparison",
        "",
    ]

    for variant in VARIANTS:
        r_sig = results[variant]["sigmoid"]
        r_iso = results[variant]["isotonic"]
        gap_info = gaps[variant]

        brier_winner = "sigmoid" if r_sig["brier"] <= r_iso["brier"] else "isotonic"
        brier_delta = abs(r_sig["brier"] - r_iso["brier"])
        ece_winner = "sigmoid" if r_sig["ece"] <= r_iso["ece"] else "isotonic"
        ece_delta = abs(r_sig["ece"] - r_iso["ece"])
        auc_gap = gap_info["gap_isotonic_minus_sigmoid"]
        gap_ci_low = gap_info["gap_ci_low"]
        gap_ci_high = gap_info["gap_ci_high"]
        ci_overlaps = gap_info["ci_overlaps_zero"]

        # Overlap analysis sentence
        if ci_overlaps:
            auc_overlap_sentence = (
                f"The 95% CI on the AUC gap [{gap_ci_low:+.4f}, {gap_ci_high:+.4f}] "
                f"straddles zero — no meaningful AUC difference between methods."
            )
        else:
            direction = "isotonic" if auc_gap > 0 else "sigmoid"
            auc_overlap_sentence = (
                f"The 95% CI on the AUC gap [{gap_ci_low:+.4f}, {gap_ci_high:+.4f}] "
                f"does not straddle zero — {direction} shows higher AUC, though on "
                "a 60-item simulated dataset this gap should be interpreted cautiously."
            )

        lines += [
            f"### {variant}",
            "",
            f"- **Brier score:** sigmoid={r_sig['brier']:.4f}, "
            f"isotonic={r_iso['brier']:.4f} — **{brier_winner} wins** "
            f"(Δ={brier_delta:.4f})",
            f"- **ECE:** sigmoid={r_sig['ece']:.4f}, "
            f"isotonic={r_iso['ece']:.4f} — **{ece_winner} wins** "
            f"(Δ={ece_delta:.4f})",
            f"- **AUC gap (isotonic − sigmoid):** {auc_gap:+.4f}. "
            f"{auc_overlap_sentence}",
            "",
        ]

    lines += [
        "---",
        "",
        "## Recommendation",
        "",
        "The following paragraph presents the empirical case for a calibration method "
        "choice. It is evidence, not the locked decision. "
        "The lock is Sam's per CLAUDE.md §15.",
        "",
    ]

    # Build recommendation paragraph based on results
    rec_lines = _build_recommendation_paragraph(results, gaps)
    lines.append(rec_lines)
    lines.append("")

    lines += [
        "---",
        "",
        "## Methodology Notes",
        "",
        "- **LOOCV:** leave-one-out cross-validation on 60 cases per variant.",
        f"- **RF hyperparameters:** n_estimators=100, random_state={SEED}, n_jobs=1.",
        "  Identical to scoring.train_classifier (no hyperparameter drift).",
        "- **Calibration:** CalibratedClassifierCV(method=<method>, cv=3).",
        f"- **ECE:** {ECE_N_BINS} equal-frequency bins (deciles). Equal-frequency bins "
        "preferred over equal-width on n=60 to avoid empty bins in sparse regions.",
        f"- **Bootstrap CI:** {N_BOOTSTRAP:,} resamples with replacement on OOF probs. "
        f"Same approach as scoring.train_classifier.",
        f"- **Seed:** MASTER_SEED={SEED} throughout. Fully deterministic.",
        "",
        "---",
        "",
        "> " + SIMULATED_DATA_CAVEAT,
        "",
    ]

    return "\n".join(lines)


def _build_recommendation_paragraph(
    results: dict[str, dict[str, dict[str, Any]]],
    gaps: dict[str, dict[str, Any]],
) -> str:
    """Build the empirical recommendation paragraph.

    Reads the 4-cell results and states the empirical case without making
    the lock decision.

    Args:
        results: Nested dict keyed by variant -> method -> result dict.
        gaps: Dict keyed by variant -> gap analysis dict.

    Returns:
        Recommendation paragraph as a markdown string.
    """
    # Tally which method wins Brier and ECE across both variants
    brier_wins: dict[str, int] = {"sigmoid": 0, "isotonic": 0}
    ece_wins: dict[str, int] = {"sigmoid": 0, "isotonic": 0}
    auc_gaps_straddle_zero: list[bool] = []

    for variant in VARIANTS:
        r_sig = results[variant]["sigmoid"]
        r_iso = results[variant]["isotonic"]
        if r_sig["brier"] <= r_iso["brier"]:
            brier_wins["sigmoid"] += 1
        else:
            brier_wins["isotonic"] += 1
        if r_sig["ece"] <= r_iso["ece"]:
            ece_wins["sigmoid"] += 1
        else:
            ece_wins["isotonic"] += 1
        auc_gaps_straddle_zero.append(gaps[variant]["ci_overlaps_zero"])

    all_auc_gaps_straddle = all(auc_gaps_straddle_zero)

    brier_leader = max(brier_wins, key=lambda k: brier_wins[k])
    ece_leader = max(ece_wins, key=lambda k: ece_wins[k])
    consistent_calibration_winner = brier_leader == ece_leader

    # Summarise per-variant Brier/ECE numbers for the paragraph
    hyb_sig = results["hybrid"]["sigmoid"]
    hyb_iso = results["hybrid"]["isotonic"]
    ind_sig = results["independent"]["sigmoid"]
    ind_iso = results["independent"]["isotonic"]

    paragraph_parts: list[str] = []

    if consistent_calibration_winner:
        winner = brier_leader
        loser = "isotonic" if winner == "sigmoid" else "sigmoid"
        paragraph_parts.append(
            f"**The empirical case for {winner}:** "
            f"Across both dataset variants, {winner} produces lower Brier score and "
            f"lower ECE than {loser}. "
            f"Hybrid — sigmoid Brier={hyb_sig['brier']:.4f} / ECE={hyb_sig['ece']:.4f} "
            f"vs isotonic Brier={hyb_iso['brier']:.4f} / ECE={hyb_iso['ece']:.4f}. "
            f"Independent — sigmoid Brier={ind_sig['brier']:.4f}"
            f" / ECE={ind_sig['ece']:.4f} "
            f"vs isotonic Brier={ind_iso['brier']:.4f}"
            f" / ECE={ind_iso['ece']:.4f}. "
        )
    else:
        # Mixed — Brier and ECE disagree, or split across variants
        paragraph_parts.append(
            f"**The empirical picture is mixed.** "
            f"Brier score favours {brier_leader} "
            f"({brier_wins[brier_leader]}/2 variants) "
            f"while ECE favours {ece_leader} ({ece_wins[ece_leader]}/2 variants). "
            f"Hybrid — sigmoid Brier={hyb_sig['brier']:.4f}"
            f" / ECE={hyb_sig['ece']:.4f} "
            f"vs isotonic Brier={hyb_iso['brier']:.4f}"
            f" / ECE={hyb_iso['ece']:.4f}. "
            f"Independent — sigmoid Brier={ind_sig['brier']:.4f}"
            f" / ECE={ind_sig['ece']:.4f} "
            f"vs isotonic Brier={ind_iso['brier']:.4f}"
            f" / ECE={ind_iso['ece']:.4f}. "
        )

    if all_auc_gaps_straddle:
        paragraph_parts.append(
            "AUC-ROC is identical to within bootstrap noise in both variants — "
            "the calibration method choice does not affect discrimination, "
            "only the probability estimates' reliability."
        )
    else:
        any_non_straddle = [
            v for v in VARIANTS if not gaps[v]["ci_overlaps_zero"]
        ]
        paragraph_parts.append(
            f"AUC-ROC differs meaningfully in variant(s) {any_non_straddle} — "
            "this warrants caution before treating the methods as equivalent "
            "on discrimination as well as calibration."
        )

    paragraph_parts.append(
        "Isotonic calibration is known to overfit on small calibration sets "
        "(each LOOCV fold uses 59 training samples split cv=3; isotonic has more "
        "degrees of freedom than Platt scaling). On n=60 simulated cases, overfitting "
        "risk is a legitimate concern and may explain any Brier/ECE difference. "
        "Sigmoid (Platt) scaling is the more conservative choice for small datasets "
        "and aligns with the provisional lock in STATE.md. "
        "The reliability diagrams above are the primary visual evidence; "
        "examine them alongside these numbers before ratifying."
    )

    return " ".join(paragraph_parts)


# ---------------------------------------------------------------------------
# JSON helper
# ---------------------------------------------------------------------------


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays to JSON-safe Python types.

    Args:
        obj: Object to convert.

    Returns:
        JSON-serialisable version of obj.
    """
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    return obj


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run calibration analysis for both variants and methods, write outputs."""
    overall_t0 = time.monotonic()

    print("CASCADE — run_calibration.py")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Seed: {SEED}  |  Bootstrap resamples: {N_BOOTSTRAP:,}")
    print(f"ECE bins: {ECE_N_BINS} equal-frequency")
    print()
    print(
        "Results note: Results on simulated data demonstrate that the CASCADE "
        "methodology is sound in principle. They do not demonstrate that real-world "
        "deepfakes exhibit these propagation patterns at the rate the simulation "
        "assumes. Real-world validation is explicit future work."
    )
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Compute OOF probs, metrics, and reliability diagrams for all 4 cells
    # -------------------------------------------------------------------------

    results: dict[str, dict[str, dict[str, Any]]] = {}
    x_mats: dict[str, np.ndarray] = {}
    y_arrays: dict[str, np.ndarray] = {}

    for variant in VARIANTS:
        print(f"{'='*65}")
        print(f"VARIANT: {variant}")
        print(f"{'='*65}")
        x_mat, y, case_ids = load_dataset(variant)
        x_mats[variant] = x_mat
        y_arrays[variant] = y
        print(
            f"  Loaded {len(case_ids)} cases "
            f"({int(sum(y == 0))} authentic / {int(sum(y == 1))} synthetic)"
        )
        results[variant] = {}

        for method in METHODS:
            r = run_variant_method(variant, method, x_mat, y)
            results[variant][method] = r
            print(
                f"    AUC={r['auc']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]  "
                f"Brier={r['brier']:.4f}  ECE={r['ece']:.4f}"
            )

    # -------------------------------------------------------------------------
    # AUC gap analysis: sigmoid vs isotonic within each variant
    # -------------------------------------------------------------------------

    print()
    print("[*] Computing sigmoid vs isotonic AUC gap CIs...")
    gaps: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        y = y_arrays[variant]
        gap_info = compute_variant_gap(
            results[variant]["sigmoid"],
            results[variant]["isotonic"],
            y,
        )
        gaps[variant] = gap_info
        gap_val = gap_info["gap_isotonic_minus_sigmoid"]
        print(
            f"  {variant}: gap (iso-sig) = {gap_val:+.4f}  "
            f"95% CI [{gap_info['gap_ci_low']:+.4f}, "
            f"{gap_info['gap_ci_high']:+.4f}]  "
            f"CI straddles 0: {gap_info['ci_overlaps_zero']}"
        )

    # -------------------------------------------------------------------------
    # Write calibration_report.json
    # -------------------------------------------------------------------------

    generated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    json_results: dict[str, Any] = {
        "schema": "calibration_report_v1",
        "generated_at_utc": generated_at,
        "master_seed": SEED,
        "n_bootstrap_resamples": N_BOOTSTRAP,
        "ece_n_bins": ECE_N_BINS,
        "ece_bin_method": "equal-frequency (deciles)",
        "calibration_methods": METHODS,
        "variants": VARIANTS,
        "results": {
            variant: {
                method: {
                    k: v
                    for k, v in results[variant][method].items()
                    if k != "bin_stats"  # exclude verbose bin stats from JSON
                }
                for method in METHODS
            }
            for variant in VARIANTS
        },
        "bin_stats": {
            variant: {
                method: results[variant][method]["bin_stats"] for method in METHODS
            }
            for variant in VARIANTS
        },
        "auc_gaps_sigmoid_vs_isotonic": gaps,
        "results_note": SIMULATED_DATA_CAVEAT,
    }

    json_path = OUTPUT_DIR / "calibration_report.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(_to_json_safe(json_results), fh, indent=2)
        fh.write("\n")
    print(f"\n[+] Written: {json_path}")

    # -------------------------------------------------------------------------
    # Write calibration_report.md
    # -------------------------------------------------------------------------

    md_content = build_markdown_report(results, gaps, generated_at)
    md_path = OUTPUT_DIR / "calibration_report.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_content)
    print(f"[+] Written: {md_path}")

    # -------------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------------

    total_elapsed = time.monotonic() - overall_t0

    print()
    print("=" * 65)
    print("CALIBRATION SUMMARY")
    print("=" * 65)
    print(
        f"\n{'Variant':<15} {'Method':<12} {'AUC':>8} {'95% CI':<22} "
        f"{'Brier':>8} {'ECE':>8}"
    )
    print("-" * 75)
    for variant in VARIANTS:
        for method in METHODS:
            r = results[variant][method]
            ci_str = f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            print(
                f"{variant:<15} {method:<12} {r['auc']:>8.4f} {ci_str:<22} "
                f"{r['brier']:>8.4f} {r['ece']:>8.4f}"
            )

    print()
    print("AUC gap (isotonic - sigmoid) by variant:")
    for variant in VARIANTS:
        g = gaps[variant]
        print(
            f"  {variant}: {g['gap_isotonic_minus_sigmoid']:+.4f}  "
            f"CI [{g['gap_ci_low']:+.4f}, {g['gap_ci_high']:+.4f}]  "
            f"straddles 0: {g['ci_overlaps_zero']}"
        )

    print(f"\n[+] Total runtime: {total_elapsed:.1f}s")
    print(f"[+] Output directory: {OUTPUT_DIR}")
    print()
    print(f"[*] {SIMULATED_DATA_CAVEAT}")


if __name__ == "__main__":
    main()
