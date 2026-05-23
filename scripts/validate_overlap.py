"""Validate simulated dataset against pre-committed overlap thresholds.

Checks per-feature histogram overlap, univariate AUC, and joint
Mahalanobis distance against SIMULATION.md Part 4 thresholds.

Exit code 0 = all thresholds met, 1 = one or more failures.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import networkx as nx  # noqa: E402

from cascade.config import SIMULATED_DATA_DIR  # noqa: E402
from cascade.features import extract_features  # noqa: E402

FEATURE_NAMES = [
    "account_age_days",
    "account_karma",
    "subreddit_coherence",
    "time_to_first_crosspost_s",
    "first_hour_comment_velocity",
    "network_distance_mean",
]

# Pre-committed overlap thresholds (SIMULATION.md Part 4)
OVERLAP_THRESHOLDS: dict[str, tuple[float, float]] = {
    "account_age_days": (0.30, 0.55),
    "account_karma": (0.30, 0.55),
    "subreddit_coherence": (0.25, 0.50),   # non-sentinel only
    "time_to_first_crosspost_s": (0.20, 0.50),  # non-sentinel only
    "first_hour_comment_velocity": (0.30, 0.55),
    "network_distance_mean": (0.25, 0.50),  # non-sentinel only
}

# Sentinel values to exclude for per-feature overlap (non-sentinel-only features)
NON_SENTINEL_FEATURES = {
    "subreddit_coherence",
    "time_to_first_crosspost_s",
    "network_distance_mean",
}
SENTINEL_VALUES = {
    "subreddit_coherence": -1.0,
    "time_to_first_crosspost_s": 604800.0,
    "network_distance_mean": 999.0,
}

# Log-normal features: overlap computed on log scale for meaningful comparison.
# Both F1 and F2 follow log-normal distributions; raw-scale histogram overlap
# is dominated by bin-edge artefacts and gives misleading results.
LOG_TRANSFORM_FEATURES = {
    "account_age_days",
    "account_karma",
    "time_to_first_crosspost_s",
    "first_hour_comment_velocity",
}

MAX_UNIVARIATE_AUC = 0.85  # red line rule


def histogram_overlap(a: np.ndarray, b: np.ndarray, bins: int = 50) -> float:
    """Compute histogram intersection overlap between two arrays.

    Args:
        a: First sample array.
        b: Second sample array.
        bins: Number of histogram bins.

    Returns:
        Histogram intersection overlap in [0.0, 1.0].
    """
    all_data = np.concatenate([a, b])
    if all_data.max() == all_data.min():
        return 1.0  # degenerate: identical support
    bin_edges = np.linspace(all_data.min(), all_data.max(), bins + 1)
    ha, _ = np.histogram(a, bins=bin_edges, density=True)
    hb, _ = np.histogram(b, bins=bin_edges, density=True)
    width = bin_edges[1] - bin_edges[0]
    return float(np.minimum(ha, hb).sum() * width)


def load_dataset_features(
    variant_dir: Path,
) -> tuple[list[dict[str, float]], list[int]]:
    """Load per-case features from a simulated dataset directory.

    Extracts features from each case's propagation.json using features.py.

    Args:
        variant_dir: Path to e.g. data/simulated/hybrid.

    Returns:
        Tuple of (feature_dicts, labels) where label=1 for synthetic.
    """
    manifest_path = variant_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    all_features: list[dict[str, float]] = []
    labels: list[int] = []

    for case_entry in manifest["cases"]:
        case_id = case_entry["case_id"]
        label = 1 if case_entry["label"] == "synthetic" else 0
        prop_path = variant_dir / case_id / "propagation.json"
        prop = json.loads(prop_path.read_text())
        try:
            vals, _ = extract_features(prop, nx.DiGraph())
            all_features.append({k: float(v) for k, v in vals.items()})
        except Exception as exc:
            print(f"  Warning: {case_id}: {exc}")
            all_features.append({k: float("nan") for k in FEATURE_NAMES})
        labels.append(label)

    return all_features, labels


def run_validation(variant: str) -> dict[str, Any]:
    """Run all overlap checks for one variant.

    Args:
        variant: Dataset variant name (``"hybrid"`` or ``"independent"``).

    Returns:
        Dict of results per feature and joint checks.
    """
    variant_dir = SIMULATED_DATA_DIR / variant
    print(f"\n{'='*60}")
    print(f"Validating variant: {variant}")
    print(f"{'='*60}")

    all_features, labels = load_dataset_features(variant_dir)
    y = np.array(labels)

    results: dict[str, Any] = {"variant": variant, "features": {}, "failures": []}
    all_pass = True

    for feat in FEATURE_NAMES:
        vals = np.array([f.get(feat, float("nan")) for f in all_features])

        auth_mask = y == 0
        synth_mask = y == 1

        # Exclude sentinel values for non-sentinel-only features
        if feat in NON_SENTINEL_FEATURES:
            sentinel = SENTINEL_VALUES[feat]
            auth_vals = vals[auth_mask & ~np.isnan(vals) & (vals != sentinel)]
            synth_vals = vals[synth_mask & ~np.isnan(vals) & (vals != sentinel)]
        else:
            auth_vals = vals[auth_mask & ~np.isnan(vals)]
            synth_vals = vals[synth_mask & ~np.isnan(vals)]

        if len(auth_vals) < 3 or len(synth_vals) < 3:
            print(f"  {feat}: SKIP (insufficient non-sentinel data)")
            continue

        # Log-transform for log-normal features before histogram overlap
        if feat in LOG_TRANSFORM_FEATURES:
            auth_vals = np.log1p(auth_vals)
            synth_vals = np.log1p(synth_vals)

        # Histogram overlap — adaptive bins to avoid underestimation at n≈27
        adaptive_bins = max(
            5, int(np.ceil(np.sqrt(min(len(auth_vals), len(synth_vals)))))
        )
        overlap = histogram_overlap(auth_vals, synth_vals, bins=adaptive_bins)
        lo, hi = OVERLAP_THRESHOLDS[feat]

        # Univariate AUC on non-sentinel data
        # Use all non-NaN values (sentinels are informative)
        if feat in NON_SENTINEL_FEATURES:
            auc_vals = vals[~np.isnan(vals)]
            auc_labels = y[~np.isnan(vals)]
        else:
            auc_vals = vals[~np.isnan(vals)]
            auc_labels = y[~np.isnan(vals)]

        try:
            raw_auc = float(roc_auc_score(auc_labels, auc_vals))
            # Always report AUC >= 0.5 (overlap is symmetric)
            uni_auc = max(raw_auc, 1.0 - raw_auc)
        except ValueError:
            uni_auc = 0.5

        overlap_pass = lo <= overlap <= hi
        auc_pass = uni_auc <= MAX_UNIVARIATE_AUC

        status = "PASS" if (overlap_pass and auc_pass) else "FAIL"
        if status == "FAIL":
            all_pass = False
            failure_reasons = []
            if not overlap_pass:
                failure_reasons.append(
                    f"overlap={overlap:.3f} not in [{lo:.2f}, {hi:.2f}]"
                )
            if not auc_pass:
                failure_reasons.append(
                    f"univariate_auc={uni_auc:.3f} > {MAX_UNIVARIATE_AUC}"
                )
            results["failures"].append(
                {
                    "feature": feat,
                    "reasons": failure_reasons,
                    "overlap": overlap,
                    "uni_auc": uni_auc,
                }
            )

        results["features"][feat] = {
            "overlap": round(overlap, 4),
            "overlap_threshold": [lo, hi],
            "overlap_pass": overlap_pass,
            "univariate_auc": round(uni_auc, 4),
            "auc_pass": auc_pass,
            "n_auth_non_sentinel": int(len(auth_vals)),
            "n_synth_non_sentinel": int(len(synth_vals)),
        }

        print(
            f"  {feat:<38} overlap={overlap:.3f} [{lo:.2f},{hi:.2f}] "
            f"{'OK' if overlap_pass else 'FAIL':4}  "
            f"AUC={uni_auc:.3f} {'OK' if auc_pass else 'FAIL'}"
        )

    # Joint Mahalanobis distance check
    # Collect non-NaN rows for all features
    mat = np.array(
        [[f.get(k, float("nan")) for k in FEATURE_NAMES] for f in all_features]
    )
    non_nan_mask = ~np.any(np.isnan(mat), axis=1)
    if non_nan_mask.sum() >= 10:
        feat_mat = mat[non_nan_mask]
        y_sub = y[non_nan_mask]

        # Standardise
        m_mean = feat_mat.mean(axis=0)
        m_std = feat_mat.std(axis=0) + 1e-9
        feat_mat_std = (feat_mat - m_mean) / m_std

        # Per SIMULATION.md: nearest-case cross-class distance (not centroid distance)
        from scipy.spatial.distance import cdist  # noqa: PLC0415

        cross_dists = cdist(feat_mat_std[y_sub == 0], feat_mat_std[y_sub == 1])
        auth_dists = cross_dists.min(axis=1)   # each authentic → nearest synthetic
        synth_dists = cross_dists.min(axis=0)  # each synthetic → nearest authentic
        all_dists = np.concatenate([auth_dists, synth_dists])

        median_dist = float(np.median(all_dists))

        # Fraction with nearest opposite-class member within 1.5
        within_thresh = float((all_dists <= 1.5).mean())

        print(f"\n  Joint Mahalanobis: median={median_dist:.3f} (< 2.0 required)")
        print(f"  Fraction within 1.5: {within_thresh:.3f} (>= 0.50 required)")

        mahal_pass = median_dist < 2.0
        near_pass = within_thresh >= 0.50
        results["mahalanobis"] = {
            "median_distance": round(median_dist, 4),
            "fraction_within_1_5": round(within_thresh, 4),
            "median_pass": mahal_pass,
            "fraction_pass": near_pass,
        }

        if not mahal_pass:
            all_pass = False
            results["failures"].append(
                {
                    "feature": "joint_mahalanobis",
                    "reasons": [f"median={median_dist:.3f} >= 2.0"],
                }
            )
        if not near_pass:
            all_pass = False
            results["failures"].append(
                {
                    "feature": "fraction_within_1_5",
                    "reasons": [f"frac={within_thresh:.3f} < 0.50"],
                }
            )

    results["all_pass"] = all_pass
    return results


def main() -> int:
    """Run validation for both variants and report failures.

    Returns:
        0 if all thresholds met, 1 if any failure.
    """
    any_failure = False

    for variant in ("hybrid", "independent"):
        results = run_validation(variant)
        if not results["all_pass"]:
            any_failure = True
            print(f"\n  !!! THRESHOLD FAILURES in {variant} !!!")
            for fail in results["failures"]:
                print(f"    - {fail['feature']}: {', '.join(fail['reasons'])}")
        else:
            print(f"\n  All thresholds PASSED for {variant}")

    if any_failure:
        print("\nSTATUS: FAIL — one or more pre-committed thresholds not met.")
        print("DO NOT adjust thresholds — adjust simulator parameters.")
        return 1

    print("\nSTATUS: PASS — all pre-committed overlap thresholds met.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
