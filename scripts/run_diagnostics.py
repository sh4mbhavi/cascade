"""Run all six SIMULATION.md Part 6 diagnostic outputs for both simulator variants.

Produces the following diagnostics for each of hybrid and independent variants:
  1. Per-feature univariate AUC with 10,000-resample bootstrap CI (JSON + MD)
  2. Per-feature univariate AUC excluding sentinel cases (JSON + MD)
  3. Confusion matrices at thresholds 0.3, 0.4, 0.5, 0.6, 0.7 (JSON + MD)
  4. Permutation feature importance with bootstrap CI (JSON + MD)
  5. Pairwise feature H-statistic on top-3 features (JSON + MD)
  6. 3-5 most informative misclassified cases at threshold 0.5 (JSON + MD)

Output directory: cases/SIM-RESULTS-v0.5.0/diagnostic/<variant>/

Approach for Diagnostic 4 (importance CI):
  The per-repeat importances from a SINGLE permutation_importance run
  (n_repeats=100) are bootstrapped by resampling the 100 per-repeat
  importance values per feature with replacement (500 resamples).
  This is the "cheaper approximate" approach documented in the prompt.
  Avoids 500 × full model retrains, keeping total runtime < 10 min.

Approach for Diagnostic 5 (H-statistic):
  sklearn.inspection.partial_dependence on a 20×20 grid.
  H_jk^2 = sum((PD_jk - PD_j - PD_k)^2) / sum(PD_jk^2)
  evaluated on grid. 3 pairs from top-3 features.
  20×20 = 400 grid points: negligible compute.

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
from math import isfinite, isnan
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cascade.config import (  # noqa: E402
    F3_SENTINEL,
    F4_SENTINEL,
    F6_SENTINEL,
    MASTER_SEED,
    SIMULATED_DATA_DIR,
)
from cascade.features import extract_features  # noqa: E402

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

SENTINEL_VALUES: dict[str, float] = {
    "subreddit_coherence": F3_SENTINEL,        # -1.0
    "time_to_first_crosspost_s": F4_SENTINEL,  # 604800.0
    "network_distance_mean": F6_SENTINEL,      # 999.0
}
# F1, F2, F5 have no sentinel
SENTINEL_FEATURES = set(SENTINEL_VALUES.keys())

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

BOOT_AUC_N = 10_000   # diagnostic 1+2: univariate AUC CI resamples
BOOT_IMP_N = 500      # diagnostic 4: importance CI resamples of per-repeat array
PERM_REPEATS = 100    # diagnostic 4: permutation repeats (matches train_classifier)
PD_GRID_N = 20        # diagnostic 5: grid size each axis

OUTPUT_BASE = PROJECT_ROOT / "cases" / "SIM-RESULTS-v0.5.0" / "diagnostic"
TRAINING_REPORT = (
    PROJECT_ROOT / "cases" / "SIM-RESULTS-v0.5.0" / "training" / "training_report.json"
)


# ---------------------------------------------------------------------------
# JSON serialisation helpers
# ---------------------------------------------------------------------------


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and NaN/Inf to JSON-safe types.

    Args:
        obj: Arbitrary Python or numpy object.

    Returns:
        JSON-serialisable version of *obj*.
    """
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.floating | float):
        v = float(obj)
        if isnan(v):
            return None
        if not isfinite(v):
            return None
        return v
    if isinstance(obj, np.integer | int):
        return int(obj)
    if isinstance(obj, bool):
        return bool(obj)
    return obj


def write_json(path: Path, data: Any) -> None:
    """Write JSON-safe data to *path*, creating parent directories.

    Args:
        path: Destination file path.
        data: Data to serialise (must be convertible by _json_safe).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(data), fh, indent=2)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_dataset(
    variant: str,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[dict[str, Any]]]:
    """Load all 60 cases from a simulator variant.

    Args:
        variant: ``"hybrid"`` or ``"independent"``.

    Returns:
        Tuple of:
        - features_df: DataFrame with FEATURE_NAMES columns (NaN = missing).
        - y: int array (0=authentic, 1=synthetic).
        - case_ids: list of case_id strings in row order.
        - metadata_list: per-case metadata dicts (for diagnostics 6).
    """
    variant_dir = SIMULATED_DATA_DIR / variant
    manifest_path = variant_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows: list[dict[str, float]] = []
    labels: list[int] = []
    case_ids: list[str] = []
    meta_list: list[dict[str, Any]] = []

    for entry in manifest["cases"]:
        case_id = entry["case_id"]
        label = 1 if entry["label"] == "synthetic" else 0
        prop_path = variant_dir / case_id / "propagation.json"
        meta_path = variant_dir / case_id / "metadata.json"

        prop = json.loads(prop_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        try:
            vals, _ = extract_features(prop, nx.DiGraph())
            rows.append({k: float(v) for k, v in vals.items()})
        except Exception as exc:
            print(f"  Warning: {case_id}: {exc}")
            rows.append({k: float("nan") for k in FEATURE_NAMES})

        labels.append(label)
        case_ids.append(case_id)
        meta_list.append(meta)

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    return df, np.array(labels), case_ids, meta_list


def impute_median(df: pd.DataFrame) -> tuple[np.ndarray, list[float]]:
    """Median-impute NaN in feature matrix (sentinels are real values, not NaN).

    Args:
        df: DataFrame with FEATURE_NAMES columns.

    Returns:
        Tuple of (imputed X array, list of column medians).
    """
    x_raw = df[FEATURE_NAMES].values.astype(float)
    col_medians = np.nanmedian(x_raw, axis=0)
    x_mat = np.where(np.isnan(x_raw), col_medians, x_raw)
    return x_mat, [float(v) for v in col_medians]


# ---------------------------------------------------------------------------
# LOOCV out-of-fold probabilities (inline, mirrors train_classifier)
# ---------------------------------------------------------------------------


def compute_oof_probs(x_mat: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Run LOOCV to produce out-of-fold predicted probabilities P(synthetic).

    Uses identical hyperparameters to cascade.scoring.train_classifier:
    RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1) +
    CalibratedClassifierCV(rf, method='sigmoid', cv=3).

    Args:
        x_mat: Imputed feature matrix, shape (n_samples, n_features).
        y: Binary label array (1=synthetic, 0=authentic).
        seed: Random seed.

    Returns:
        Array of shape (n_samples,) with P(synthetic) values.
    """
    loo = LeaveOneOut()
    oof_probs = np.zeros(len(y))
    for train_idx, test_idx in loo.split(x_mat):
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
        cal = CalibratedClassifierCV(rf, method="sigmoid", cv=3)
        cal.fit(x_mat[train_idx], y[train_idx])
        oof_probs[test_idx] = cal.predict_proba(x_mat[test_idx])[:, 1]
    return oof_probs


def train_final_model(
    x_mat: np.ndarray, y: np.ndarray, seed: int
) -> CalibratedClassifierCV:
    """Train calibrated RF on full dataset.

    Args:
        x_mat: Feature matrix.
        y: Labels.
        seed: Random seed.

    Returns:
        Trained CalibratedClassifierCV estimator.
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    cal = CalibratedClassifierCV(rf, method="sigmoid", cv=3)
    cal.fit(x_mat, y)
    return cal


# ---------------------------------------------------------------------------
# Diagnostic 1 + 2: per-feature univariate AUC with bootstrap CI
# ---------------------------------------------------------------------------


def univariate_auc_bootstrap(
    vals: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Compute univariate AUC and bootstrap 95% CI for one feature.

    AUC is always reported >= 0.5 (direction of discrimination is symmetric).

    Args:
        vals: Feature values (no NaN, no filtering — caller applies masks).
        y: Matching binary labels.
        n_boot: Number of bootstrap resamples.
        seed: Random seed.

    Returns:
        Dict with keys: auc, ci_low, ci_high, n.
    """
    if len(np.unique(y)) < 2 or len(vals) < 4:
        return {"auc": None, "ci_low": None, "ci_high": None, "n": int(len(vals))}

    raw_auc = float(roc_auc_score(y, vals))
    auc = max(raw_auc, 1.0 - raw_auc)

    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    for _ in range(n_boot):
        idx = rng.choice(len(vals), size=len(vals), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            ba = float(roc_auc_score(y[idx], vals[idx]))
            boot_aucs.append(max(ba, 1.0 - ba))
        except ValueError:
            pass

    if not boot_aucs:
        return {"auc": auc, "ci_low": None, "ci_high": None, "n": int(len(vals))}

    ci_low = float(np.percentile(boot_aucs, 2.5))
    ci_high = float(np.percentile(boot_aucs, 97.5))
    return {"auc": auc, "ci_low": ci_low, "ci_high": ci_high, "n": int(len(vals))}


def diag_1_2_univariate_auc(
    df: pd.DataFrame,
    y: np.ndarray,
    out_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Run diagnostics 1 and 2: univariate AUC with and without sentinel rows.

    Diagnostic 1: All non-NaN rows for each feature.
    Diagnostic 2: Additionally exclude sentinel-valued rows for F3, F4, F6.

    Bootstrap CI: BOOT_AUC_N = 10,000 resamples (cheap; these are scalar AUC
    resamples, not model retrains).

    Args:
        df: Feature DataFrame (may contain NaN).
        y: Binary label array.
        out_dir: Output directory for this variant.
        seed: Random seed.

    Returns:
        Dict containing full_auc and nosent_auc per feature.
    """
    results: dict[str, Any] = {}
    feat_seed = seed

    for feat in FEATURE_NAMES:
        feat_seed += 1  # distinct sub-seed per feature
        vals = df[feat].values.astype(float)

        # --- Diagnostic 1: all non-NaN ---
        mask_full = ~np.isnan(vals)
        r1 = univariate_auc_bootstrap(
            vals[mask_full], y[mask_full], BOOT_AUC_N, feat_seed
        )

        # --- Diagnostic 2: non-NaN AND non-sentinel ---
        if feat in SENTINEL_FEATURES:
            sentinel = SENTINEL_VALUES[feat]
            mask_nosent = mask_full & (vals != sentinel)
        else:
            mask_nosent = mask_full  # F1, F2, F5: no sentinel to exclude

        r2 = univariate_auc_bootstrap(
            vals[mask_nosent], y[mask_nosent], BOOT_AUC_N, feat_seed + 10000
        )

        results[feat] = {
            "full": r1,
            "no_sentinel": r2,
            "n_sentinel_excluded": int(mask_full.sum() - mask_nosent.sum()),
            "has_sentinel": feat in SENTINEL_FEATURES,
            "sentinel_value": SENTINEL_VALUES.get(feat),
        }

    # Build comparison table for markdown
    md_rows = []
    for feat, r in results.items():
        f = r["full"]
        ns = r["no_sentinel"]
        auc_s = f"{f['auc']:.3f}" if f["auc"] is not None else "N/A"
        ci_s = (
            f"[{f['ci_low']:.3f}, {f['ci_high']:.3f}]"
            if f["ci_low"] is not None
            else "N/A"
        )
        auc_ns = f"{ns['auc']:.3f}" if ns["auc"] is not None else "N/A"
        ci_ns = (
            f"[{ns['ci_low']:.3f}, {ns['ci_high']:.3f}]"
            if ns["ci_low"] is not None
            else "N/A"
        )
        n_excl = r["n_sentinel_excluded"]
        md_rows.append(
            f"| {feat} | {auc_s} | {ci_s} | {f['n']} | "
            f"{auc_ns} | {ci_ns} | {ns['n']} | {n_excl} |"
        )

    md = [
        "# Diagnostic 1+2: Per-Feature Univariate AUC",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is sound "
        "in principle. They do not demonstrate that real-world deepfakes exhibit these "
        "propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
        f"Bootstrap CI: {BOOT_AUC_N:,} resamples. AUC always reported ≥ 0.5.",
        "",
        "| Feature | AUC (full) | 95% CI | N (full) | "
        "AUC (no sentinel) | 95% CI | N (no sent) | N excl. |",
        "|---|---|---|---|---|---|---|---|",
        *md_rows,
        "",
        "**Notes:**",
        "- F3 sentinel: -1.0 (default subreddit — no coherence score).",
        "- F4 sentinel: 604800.0 (no crosspost observed in 7-day window).",
        "- F6 sentinel: 999.0 (disconnected/insufficient engagers).",
        "- AUC direction: values closer to 1.0 indicate higher feature values "
        "predict synthetic; closer to 0.5 indicates poor univariate discrimination.",
    ]

    write_json(out_dir / "diag_1_2_univariate_auc.json", results)
    (out_dir / "diag_1_2_univariate_auc.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    return results


# ---------------------------------------------------------------------------
# Diagnostic 3: Confusion matrices at multiple thresholds
# ---------------------------------------------------------------------------


def diag_3_confusion_matrices(
    oof_probs: np.ndarray,
    y: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    """Produce confusion matrices at 5 probability thresholds.

    Uses out-of-fold probabilities from LOOCV for honest evaluation.

    Args:
        oof_probs: LOOCV out-of-fold P(synthetic) array.
        y: True binary labels.
        out_dir: Output directory.

    Returns:
        Dict with per-threshold confusion matrix and metrics.
    """
    results: dict[str, Any] = {}
    md_sections = [
        "# Diagnostic 3: Confusion Matrices at Multiple Thresholds",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is "
        "sound in principle. They do not demonstrate that real-world deepfakes "
        "exhibit these propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
        "Out-of-fold LOOCV probabilities used for honest evaluation (no data leakage).",
        "",
    ]

    for thresh in THRESHOLDS:
        preds = (oof_probs >= thresh).astype(int)
        cm = confusion_matrix(y, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        try:
            prec = float(precision_score(y, preds, zero_division=0))
            rec = float(recall_score(y, preds, zero_division=0))
            f1 = float(f1_score(y, preds, zero_division=0))
        except Exception:
            prec, rec, f1 = 0.0, 0.0, 0.0

        results[str(thresh)] = {
            "threshold": float(thresh),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "accuracy": float((tp + tn) / len(y)),
        }

        md_sections.extend([
            f"## Threshold = {thresh}",
            "",
            "|  | Pred Authentic | Pred Synthetic |",
            "|---|---|---|",
            f"| **True Authentic** | TN={tn} | FP={fp} |",
            f"| **True Synthetic** | FN={fn} | TP={tp} |",
            "",
            f"Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f} | "
            f"Accuracy: {(tp+tn)/len(y):.3f}",
            "",
        ])

    write_json(out_dir / "diag_3_confusion_matrices.json", results)
    (out_dir / "diag_3_confusion_matrices.md").write_text(
        "\n".join(md_sections) + "\n", encoding="utf-8"
    )

    return results


# ---------------------------------------------------------------------------
# Diagnostic 4: Permutation importance with bootstrap CI
# ---------------------------------------------------------------------------


def diag_4_importance_ci(
    model: CalibratedClassifierCV,
    x_mat: np.ndarray,
    y: np.ndarray,
    out_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Permutation importance point estimate + approximate bootstrap CI.

    Approach: run permutation_importance once with n_repeats=PERM_REPEATS=100.
    Then bootstrap the per-repeat importance array (shape [n_features, n_repeats])
    by resampling the 100 repeat columns BOOT_IMP_N=500 times with replacement
    to approximate the sampling distribution.

    This is the cheaper approximate approach. Clearly documented here and in
    the output JSON metadata. Avoids 500 full model retrains (~50× cheaper).

    Args:
        model: Trained calibrated RF on full dataset.
        x_mat: Imputed feature matrix.
        y: Labels.
        out_dir: Output directory.
        seed: Random seed.

    Returns:
        Dict with feature importance means, CIs, and methodology note.
    """
    perm = permutation_importance(
        model, x_mat, y, n_repeats=PERM_REPEATS, random_state=seed, n_jobs=1
    )
    # perm.importances shape: (n_features, n_repeats)
    rng = np.random.default_rng(seed)

    results: dict[str, Any] = {}
    for i, feat in enumerate(FEATURE_NAMES):
        repeats = perm.importances[i]  # shape (n_repeats,)
        mean_imp = float(np.mean(repeats))

        # Bootstrap CI by resampling the repeat-level importances
        boot_means: list[float] = []
        for _ in range(BOOT_IMP_N):
            idx = rng.choice(len(repeats), size=len(repeats), replace=True)
            boot_means.append(float(np.mean(repeats[idx])))

        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))

        results[feat] = {
            "mean": mean_imp,
            "std": float(np.std(repeats)),
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "n_repeats": PERM_REPEATS,
            "n_boot_for_ci": BOOT_IMP_N,
        }

    # Sort by mean importance descending
    sorted_feats = sorted(
        results.keys(), key=lambda f: results[f]["mean"], reverse=True
    )
    top3 = sorted_feats[:3]

    md_rows = []
    for rank, feat in enumerate(sorted_feats, 1):
        r = results[feat]
        marker = " ← top-3" if feat in top3 else ""
        md_rows.append(
            f"| {rank} | {feat} | {r['mean']:.4f} | "
            f"[{r['ci_95_low']:.4f}, {r['ci_95_high']:.4f}] | "
            f"{r['std']:.4f} |{marker} |"
        )

    md = [
        "# Diagnostic 4: Permutation Feature Importance with Bootstrap CI",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is "
        "sound in principle. They do not demonstrate that real-world deepfakes "
        "exhibit these propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
        f"**Method:** Single permutation_importance run (n_repeats={PERM_REPEATS}) on "
        f"final model trained on all data. Bootstrap CI computed by resampling the "
        f"{PERM_REPEATS} per-repeat importance values {BOOT_IMP_N} times with "
        "replacement (approximate CI — avoids full model retrains). "
        "This is clearly faster than retraining the model per bootstrap replicate but "
        "underestimates CI width (no model-level variance). Documented limitation.",
        "",
        "| Rank | Feature | Mean Importance | 95% CI | Std |  |",
        "|---|---|---|---|---|---|",
        *md_rows,
        "",
        f"Top-3 features for H-statistic analysis: {', '.join(top3)}",
    ]

    output = {
        "importances": results,
        "top3_features": top3,
        "methodology": (
            f"Approximate CI: {BOOT_IMP_N} resamples of {PERM_REPEATS} per-repeat "
            "importance values (not full model retrains). Underestimates CI width "
            "relative to model-retrain bootstrap."
        ),
        "n_repeats": PERM_REPEATS,
        "n_boot_for_ci": BOOT_IMP_N,
    }

    write_json(out_dir / "diag_4_importance_ci.json", output)
    (out_dir / "diag_4_importance_ci.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    return output


# ---------------------------------------------------------------------------
# Diagnostic 5: Pairwise H-statistic on top-3 features
# ---------------------------------------------------------------------------


def _h_statistic(
    model: CalibratedClassifierCV,
    x_mat: np.ndarray,
    feature_pair: tuple[int, int],
    grid_n: int,
) -> float:
    """Compute Friedman's H-statistic for a pair of features.

    H^2_jk = sum((PD_jk(x_j, x_k) - PD_j(x_j) - PD_k(x_k))^2) /
              sum(PD_jk(x_j, x_k)^2)

    Uses sklearn.inspection.partial_dependence with a grid of grid_n × grid_n
    points.

    Args:
        model: Trained estimator.
        x_mat: Feature matrix (used as background for partial dependence).
        feature_pair: Tuple of (feature_index_j, feature_index_k).
        grid_n: Number of grid points per axis.

    Returns:
        H^2 statistic (unbounded above 0; > 0.1 suggests notable interaction).
        Returns 0.0 on any failure.
    """
    j, k = feature_pair
    try:
        # Joint PD: grid_n × grid_n
        pd_joint_result = partial_dependence(
            model, x_mat, features=[j, k], grid_resolution=grid_n, kind="average"
        )
        pd_jk = pd_joint_result["average"][0]  # shape (grid_n, grid_n)

        # Marginal PD for j (shape: grid_n,)
        pd_j_result = partial_dependence(
            model, x_mat, features=[j], grid_resolution=grid_n, kind="average"
        )
        pd_j_vals = pd_j_result["average"][0]  # shape (grid_n,)

        # Marginal PD for k (shape: grid_n,)
        pd_k_result = partial_dependence(
            model, x_mat, features=[k], grid_resolution=grid_n, kind="average"
        )
        pd_k_vals = pd_k_result["average"][0]  # shape (grid_n,)

        # Centre each PD (subtract mean) to make additive constant irrelevant
        pd_jk_c = pd_jk - pd_jk.mean()
        pd_j_c = pd_j_vals - pd_j_vals.mean()
        pd_k_c = pd_k_vals - pd_k_vals.mean()

        # H-statistic: outer-product broadcast for joint grid
        # interaction = pd_jk[i,j] - pd_j[i] - pd_k[j]
        pd_j_grid = pd_j_c[:, np.newaxis]  # (grid_n, 1)
        pd_k_grid = pd_k_c[np.newaxis, :]  # (1, grid_n)
        interaction = pd_jk_c - pd_j_grid - pd_k_grid  # (grid_n, grid_n)

        numerator = float(np.sum(interaction**2))
        denominator = float(np.sum(pd_jk_c**2))

        if denominator < 1e-12:
            return 0.0

        return float(numerator / denominator)

    except Exception as exc:
        print(f"  H-statistic failed for pair {feature_pair}: {exc}")
        return 0.0


def diag_5_h_statistic(
    model: CalibratedClassifierCV,
    x_mat: np.ndarray,
    top3_features: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Compute Friedman's H-statistic for all 3 pairs of top-3 features.

    Grid size: PD_GRID_N × PD_GRID_N = 20×20 = 400 points per pair.
    Justified: partial dependence at 400 grid points is negligible compute;
    matches standard practice for exploring interaction structure.

    Args:
        model: Trained calibrated RF (final model on all data).
        x_mat: Imputed feature matrix.
        top3_features: List of 3 feature names (ranked by importance).
        out_dir: Output directory.

    Returns:
        Dict with H-statistic for each feature pair.
    """
    # Map feature names to column indices
    feat_idx = {f: i for i, f in enumerate(FEATURE_NAMES)}
    pairs = [
        (top3_features[0], top3_features[1]),
        (top3_features[0], top3_features[2]),
        (top3_features[1], top3_features[2]),
    ]

    results: dict[str, Any] = {}
    for f1, f2 in pairs:
        pair_key = f"{f1} × {f2}"
        h2 = _h_statistic(model, x_mat, (feat_idx[f1], feat_idx[f2]), PD_GRID_N)
        # Interpret H^2 in terms of interaction strength
        if h2 < 0.05:
            interpretation = "weak"
        elif h2 < 0.15:
            interpretation = "moderate"
        else:
            interpretation = "strong"

        results[pair_key] = {
            "feature_1": f1,
            "feature_2": f2,
            "h_squared": h2,
            "h": float(h2**0.5) if h2 >= 0 else 0.0,
            "interpretation": interpretation,
        }

    md_rows = [
        f"| {r['feature_1']} | {r['feature_2']} | "
        f"{r['h_squared']:.4f} | {r['h']:.4f} | {r['interpretation']} |"
        for r in results.values()
    ]

    md = [
        "# Diagnostic 5: Pairwise Feature Interaction (H-Statistic)",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is "
        "sound in principle. They do not demonstrate that real-world deepfakes "
        "exhibit these propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
        "Friedman's H-statistic computed on the 3 pairs from the top-3 most "
        "important features (by permutation importance).",
        "",
        f"**Method:** sklearn.inspection.partial_dependence on a "
        f"{PD_GRID_N}×{PD_GRID_N} "
        f"grid ({PD_GRID_N**2} points per pair). Centred partial dependence per "
        "Friedman (2001). H² = sum(interaction²) / sum(PD_jk²). "
        "Interpretation: H² < 0.05 weak, 0.05–0.15 moderate, > 0.15 strong.",
        "",
        f"Top-3 features analysed: {', '.join(top3_features)}",
        "",
        "| Feature 1 | Feature 2 | H² | H | Interpretation |",
        "|---|---|---|---|---|",
        *md_rows,
        "",
        "**Context:** The combinatorial signal defence (STATE.md pattern 2) predicts "
        "that discrimination comes from feature combinations, not single features. "
        "H-statistic tests whether the classifier captures genuine pairwise "
        "interactions "
        "or simply additive marginal effects. Values near 0 suggest additive effects "
        "dominate; values well above 0 indicate meaningful interaction structure.",
    ]

    output = {
        "pairs": results,
        "top3_features": top3_features,
        "grid_resolution": PD_GRID_N,
        "methodology": (
            f"sklearn partial_dependence, {PD_GRID_N}×{PD_GRID_N} grid. "
            "H² = sum((PD_jk - PD_j - PD_k)^2) / sum(PD_jk^2), "
            "all terms mean-centred. Interpretation: < 0.05 weak, "
            "0.05-0.15 moderate, > 0.15 strong."
        ),
    }

    write_json(out_dir / "diag_5_h_statistic.json", output)
    (out_dir / "diag_5_h_statistic.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    return output


# ---------------------------------------------------------------------------
# Diagnostic 6: Misclassified case examples
# ---------------------------------------------------------------------------


def diag_6_misclassified(
    df: pd.DataFrame,
    y: np.ndarray,
    oof_probs: np.ndarray,
    case_ids: list[str],
    meta_list: list[dict[str, Any]],
    out_dir: Path,
    threshold: float = 0.5,
    max_cases: int = 5,
) -> dict[str, Any]:
    """Find and describe the most informative misclassified cases.

    Selects up to max_cases misclassified cases (FP + FN at threshold 0.5)
    ordered by confidence of error (highest |prob - threshold| first).

    Includes feature values, sentinel map, subgroup, and true label for each.

    Args:
        df: Feature DataFrame.
        y: True binary labels.
        oof_probs: LOOCV predicted probabilities.
        case_ids: Case IDs in row order.
        meta_list: Per-case metadata dicts.
        out_dir: Output directory.
        threshold: Decision threshold (default 0.5).
        max_cases: Maximum number of cases to report (default 5).

    Returns:
        Dict with selected case rows and summary.
    """
    preds = (oof_probs >= threshold).astype(int)
    misclass_mask = preds != y

    # Order by confidence of error: highest |prob - 0.5| first
    error_confidence = np.abs(oof_probs - threshold)
    misclass_indices = np.where(misclass_mask)[0]
    if len(misclass_indices) == 0:
        output = {
            "threshold": threshold,
            "n_misclassified": 0,
            "cases": [],
            "summary": "No misclassifications at this threshold.",
        }
        write_json(out_dir / "diag_6_misclassified.json", output)
        (out_dir / "diag_6_misclassified.md").write_text(
            "# Diagnostic 6: Misclassified Cases\n\n"
            "No misclassifications at threshold 0.5.\n",
            encoding="utf-8",
        )
        return output

    # Sort by confidence descending, then take up to max_cases
    sorted_indices = sorted(
        misclass_indices, key=lambda i: error_confidence[i], reverse=True
    )
    selected = sorted_indices[:max_cases]

    cases_out: list[dict[str, Any]] = []
    for idx in selected:
        case_id = case_ids[idx]
        meta = meta_list[idx]
        feat_row = df.iloc[idx]

        true_label_str = "authentic" if y[idx] == 0 else "synthetic"
        pred_label_str = "authentic" if preds[idx] == 0 else "synthetic"
        error_type = "FP" if (preds[idx] == 1 and y[idx] == 0) else "FN"

        feat_vals: dict[str, float | None] = {}
        sentinel_triggered: dict[str, bool] = {}
        for feat in FEATURE_NAMES:
            v = float(feat_row[feat])
            feat_vals[feat] = None if isnan(v) else v
            if feat in SENTINEL_FEATURES:
                sentinel_triggered[feat] = (v == SENTINEL_VALUES[feat])
            else:
                sentinel_triggered[feat] = False

        cases_out.append({
            "case_id": case_id,
            "row_index": int(idx),
            "true_label": true_label_str,
            "predicted_label": pred_label_str,
            "error_type": error_type,
            "predicted_prob_synthetic": float(oof_probs[idx]),
            "confidence_of_error": float(error_confidence[idx]),
            "subgroup": meta.get("subgroup", "unknown"),
            "subreddit": meta.get("subreddit", "unknown"),
            "tier": meta.get("tier", "unknown"),
            "feature_values": feat_vals,
            "sentinel_triggered": sentinel_triggered,
        })

    # --- Markdown table ---
    n_fp = sum(1 for c in cases_out if c["error_type"] == "FP")
    n_fn = sum(1 for c in cases_out if c["error_type"] == "FN")
    n_total_misc = int(misclass_mask.sum())

    md_sections = [
        "# Diagnostic 6: Misclassified Case Examples",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is "
        "sound in principle. They do not demonstrate that real-world deepfakes "
        "exhibit these propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
        f"Threshold: {threshold}. "
        f"Total misclassified: {n_total_misc}/{len(y)}. "
        f"Showing {len(cases_out)} highest-confidence errors "
        f"(FP={n_fp}, FN={n_fn}).",
        "",
    ]

    for c in cases_out:
        md_sections.extend([
            f"## {c['case_id']} — {c['error_type']}",
            "",
            f"- **True label:** {c['true_label']}",
            f"- **Predicted:** {c['predicted_label']} "
            f"(P(synthetic)={c['predicted_prob_synthetic']:.3f})",
            f"- **Subgroup:** {c['subgroup']} | Subreddit: {c['subreddit']} "
            f"| Tier: {c['tier']}",
            "",
            "| Feature | Value | Sentinel triggered |",
            "|---|---|---|",
        ])
        for feat in FEATURE_NAMES:
            v = c["feature_values"][feat]
            v_str = f"{v:.3f}" if v is not None else "NaN"
            sent = "yes" if c["sentinel_triggered"].get(feat, False) else "no"
            md_sections.append(f"| {feat} | {v_str} | {sent} |")
        md_sections.append("")

    output = {
        "threshold": threshold,
        "n_total_misclassified": n_total_misc,
        "n_shown": len(cases_out),
        "selection": "highest confidence errors (|prob - threshold| descending)",
        "cases": cases_out,
    }

    write_json(out_dir / "diag_6_misclassified.json", output)
    (out_dir / "diag_6_misclassified.md").write_text(
        "\n".join(md_sections) + "\n", encoding="utf-8"
    )

    return output


# ---------------------------------------------------------------------------
# Top-level variant runner
# ---------------------------------------------------------------------------


def run_variant(variant: str) -> dict[str, Any]:
    """Run all six diagnostics for one simulator variant.

    Args:
        variant: ``"hybrid"`` or ``"independent"``.

    Returns:
        Summary dict of headline numbers for stdout reporting.
    """
    print(f"\n{'='*65}")
    print(f"VARIANT: {variant}")
    print(f"{'='*65}")
    t0 = time.monotonic()

    out_dir = OUTPUT_BASE / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load dataset ---
    print("[1/7] Loading dataset...")
    df, y, case_ids, meta_list = load_dataset(variant)
    x_mat, col_medians = impute_median(df)
    n_auth, n_synth = sum(y == 0), sum(y == 1)
    print(f"      Loaded {len(case_ids)} cases ({n_auth} auth / {n_synth} synth)")

    # --- Check for pre-computed OOF probs from training_report.json ---
    oof_probs: np.ndarray | None = None
    if TRAINING_REPORT.exists():
        try:
            tr = json.loads(TRAINING_REPORT.read_text(encoding="utf-8"))
            vd = tr.get("variants", {}).get(variant, {})
            if vd.get("oof_probs"):
                oof_probs = np.array(vd["oof_probs"])
                print("      Using pre-computed OOF probs from training_report.json")
        except Exception as exc:
            print(f"      training_report.json read failed ({exc}), will recompute")

    # --- Compute OOF probs if not available ---
    if oof_probs is None:
        print("[2/7] Computing OOF probs via LOOCV (inline)...")
        oof_probs = compute_oof_probs(x_mat, y, MASTER_SEED)
    else:
        print("[2/7] OOF probs loaded from training_report.json (skipping LOOCV)")

    # --- Train final model for diagnostics 4+5 ---
    print("[3/7] Training final model on all data...")
    final_model = train_final_model(x_mat, y, MASTER_SEED)

    # --- Diagnostic 1+2: univariate AUC ---
    print("[4/7] Diagnostic 1+2: univariate AUC (10,000 bootstrap resamples)...")
    d12 = diag_1_2_univariate_auc(df, y, out_dir, MASTER_SEED)

    # --- Diagnostic 3: confusion matrices ---
    print("[5/7] Diagnostic 3: confusion matrices at 5 thresholds...")
    d3 = diag_3_confusion_matrices(oof_probs, y, out_dir)

    # --- Diagnostic 4: importance CI ---
    print(
        f"[6/7] Diagnostic 4: permutation importance + "
        f"{BOOT_IMP_N}-resample bootstrap CI..."
    )
    d4 = diag_4_importance_ci(final_model, x_mat, y, out_dir, MASTER_SEED)
    top3 = d4["top3_features"]

    # --- Diagnostic 5: H-statistic ---
    print(f"[7a/7] Diagnostic 5: H-statistic on top-3 ({', '.join(top3)})...")
    d5 = diag_5_h_statistic(final_model, x_mat, top3, out_dir)

    # --- Diagnostic 6: misclassified cases ---
    print("[7b/7] Diagnostic 6: misclassified cases...")
    d6 = diag_6_misclassified(df, y, oof_probs, case_ids, meta_list, out_dir)

    # --- Aggregate diagnostic_report.json ---
    elapsed = time.monotonic() - t0

    aggregate = {
        "variant": variant,
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "master_seed": MASTER_SEED,
        "elapsed_seconds": round(elapsed, 2),
        "n_cases": len(case_ids),
        "results_note": (
            "Results on simulated data demonstrate that the CASCADE methodology is "
            "sound in principle. They do not demonstrate that real-world deepfakes "
            "exhibit these propagation patterns at the rate the simulation assumes. "
            "Real-world validation is explicit future work."
        ),
        "diag_1_2_univariate_auc": d12,
        "diag_3_confusion_matrices": d3,
        "diag_4_importance_ci": d4,
        "diag_5_h_statistic": d5,
        "diag_6_misclassified": d6,
        "methodology_notes": {
            "diag_1_2_boot_n": BOOT_AUC_N,
            "diag_4_boot_n": BOOT_IMP_N,
            "diag_4_approach": (
                "Approximate CI: bootstrap of per-repeat importance array "
                f"({BOOT_IMP_N} resamples of {PERM_REPEATS} repeats). "
                "Not full-retrain bootstrap."
            ),
            "diag_5_grid_n": PD_GRID_N,
            "diag_5_approach": (
                f"sklearn partial_dependence, {PD_GRID_N}x{PD_GRID_N} grid"
            ),
        },
    }

    write_json(out_dir / "diagnostic_report.json", aggregate)

    # --- Headline summary for stdout ---
    d3_t05 = d3.get("0.5", {})
    h_vals = {k: v.get("h_squared", 0.0) for k, v in d5["pairs"].items()}

    summary = {
        "variant": variant,
        "elapsed_s": round(elapsed, 1),
        "univariate_auc": {
            f: {"full": d12[f]["full"]["auc"], "no_sent": d12[f]["no_sentinel"]["auc"]}
            for f in FEATURE_NAMES
        },
        "confusion_t05": {
            "tn": d3_t05.get("tn"),
            "fp": d3_t05.get("fp"),
            "fn": d3_t05.get("fn"),
            "tp": d3_t05.get("tp"),
            "f1": d3_t05.get("f1"),
        },
        "top3_importances": {
            f: d4["importances"][f]["mean"]
            for f in top3
        },
        "h_stats": h_vals,
        "n_misclassified": d6.get("n_total_misclassified", "?"),
    }

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run all diagnostics for both variants and print headline summary."""
    overall_t0 = time.monotonic()

    print("CASCADE run_diagnostics.py")
    print(f"Output base: {OUTPUT_BASE}")
    print(
        "\nResults note: Results on simulated data demonstrate that the CASCADE "
        "methodology is sound in principle. They do not demonstrate that real-world "
        "deepfakes exhibit these propagation patterns at the rate the simulation "
        "assumes. Real-world validation is explicit future work."
    )
    print(f"\nMaster seed: {MASTER_SEED}")
    print(f"Bootstrap AUC CI: {BOOT_AUC_N:,} resamples")
    print(
        f"Importance CI: {BOOT_IMP_N} resamples of {PERM_REPEATS}-repeat array "
        "(approximate — no full model retrains)"
    )
    print(f"PD grid: {PD_GRID_N}×{PD_GRID_N} = {PD_GRID_N**2} points per pair")
    print()

    summaries: list[dict[str, Any]] = []
    for variant in ("hybrid", "independent"):
        s = run_variant(variant)
        summaries.append(s)

    total_elapsed = time.monotonic() - overall_t0

    # --- Headline summary ---
    print("\n" + "=" * 65)
    print("HEADLINE SUMMARY")
    print("=" * 65)
    for s in summaries:
        print(f"\n--- {s['variant'].upper()} (elapsed {s['elapsed_s']}s) ---")

        print("\nPer-feature univariate AUC (full | excl. sentinel):")
        for feat, aucs in s["univariate_auc"].items():
            fa = f"{aucs['full']:.3f}" if aucs["full"] is not None else " N/A"
            ns = f"{aucs['no_sent']:.3f}" if aucs["no_sent"] is not None else " N/A"
            print(f"  {feat:<38}: {fa}  |  {ns}")

        cm = s["confusion_t05"]
        print("\nConfusion matrix @ threshold=0.5:")
        print(f"  TN={cm['tn']}  FP={cm['fp']}  FN={cm['fn']}  TP={cm['tp']}  "
              f"F1={cm['f1']:.3f}")

        print("\nTop-3 feature importances:")
        for feat, imp in s["top3_importances"].items():
            print(f"  {feat:<38}: {imp:.4f}")

        print("\nH-statistic (pairwise interaction):")
        for pair, h2 in s["h_stats"].items():
            print(f"  {pair:<55}: H²={h2:.4f}")

        print(f"\nMisclassified at threshold=0.5: {s['n_misclassified']}")

    print(f"\nTotal runtime: {total_elapsed:.1f}s")
    print("\nFiles written:")
    for variant in ("hybrid", "independent"):
        d = OUTPUT_BASE / variant
        files = sorted(f.name for f in d.iterdir() if f.is_file())
        for fn in files:
            print(f"  {d / fn}")

    print(
        "\nResults note: Results on simulated data demonstrate that the CASCADE "
        "methodology is sound in principle. They do not demonstrate that real-world "
        "deepfakes exhibit these propagation patterns at the rate the simulation "
        "assumes. Real-world validation is explicit future work."
    )


if __name__ == "__main__":
    main()
