"""Train the CASCADE Random Forest classifier on simulated dataset variants.

Loads all 60 cases from both dataset variants (hybrid and independent),
extracts features, trains a calibrated Random Forest via LOOCV, and
produces headline H1 numbers.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import sklearn
from rich.console import Console
from rich.table import Table
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cascade.config import MASTER_SEED, MODELS_DIR, SIMULATED_DATA_DIR  # noqa: E402
from cascade.features import extract_features  # noqa: E402
from cascade.scoring import FEATURE_NAMES, train_classifier  # noqa: E402

console = Console()

VARIANTS = ["hybrid", "independent"]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_dataset(variant: str) -> tuple[pd.DataFrame, list[int], list[str]]:
    """Load all 60 cases for a dataset variant.

    Reads the dataset_manifest.json, iterates cases, extracts features via
    extract_features() using the same pattern as validate_overlap.py.

    Args:
        variant: Dataset variant name (``"hybrid"`` or ``"independent"``).

    Returns:
        Tuple of (features_df, labels, case_ids).
        features_df has columns matching FEATURE_NAMES.
        labels: 1=synthetic, 0=authentic.
        case_ids: list of case_id strings in matching order.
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
            console.print(f"[yellow][!] {case_id}: {exc}[/yellow]")
            all_features.append({k: float("nan") for k in FEATURE_NAMES})
        labels.append(label)
        case_ids.append(case_id)

    df = pd.DataFrame(all_features, columns=FEATURE_NAMES)
    return df, labels, case_ids


# ---------------------------------------------------------------------------
# LOOCV loop for out-of-fold probabilities
# (mirrors the body of scoring.train_classifier without duplicating the
#  final-model training or bootstrap CI — we call train_classifier for those)
# ---------------------------------------------------------------------------


def compute_oof_probs(
    x_mat: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Run LOOCV to collect out-of-fold predicted probabilities.

    Uses identical hyperparameters to scoring.train_classifier:
    RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    + CalibratedClassifierCV(rf, method='isotonic', cv=3).

    Args:
        x_mat: Imputed feature matrix, shape (n_samples, n_features).
        y: Binary label array (1=synthetic, 0=authentic).
        seed: Random seed.

    Returns:
        Array of shape (n_samples,) with predicted P(synthetic).
    """
    loo = LeaveOneOut()
    oof_probs = np.zeros(len(y))
    for train_idx, test_idx in loo.split(x_mat):
        rf = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=1
        )
        cal = CalibratedClassifierCV(rf, method="isotonic", cv=3)
        cal.fit(x_mat[train_idx], y[train_idx])
        oof_probs[test_idx] = cal.predict_proba(x_mat[test_idx])[:, 1]
    return oof_probs


# ---------------------------------------------------------------------------
# JSON-safe conversion helpers
# ---------------------------------------------------------------------------


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars and arrays to JSON-safe Python types.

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
# Main training loop
# ---------------------------------------------------------------------------


def train_variant(variant: str) -> dict[str, Any]:
    """Train classifier for one dataset variant.

    Steps:
    1. Load dataset.
    2. Run compute_oof_probs to get out-of-fold probabilities.
    3. Call train_classifier for final model + bootstrap CI + importances.
    4. Write per-variant model report JSON alongside the joblib model.

    Args:
        variant: Dataset variant name.

    Returns:
        Result dict suitable for inclusion in the combined training_report.json.
    """
    console.rule(f"[bold cyan]Variant: {variant}[/bold cyan]")
    t0 = time.monotonic()

    # --- Load dataset ---
    console.print(f"[cyan][*][/cyan] Loading dataset: {variant}")
    df, labels, case_ids = load_dataset(variant)
    y = np.array(labels)
    console.print(
        f"[green][+][/green] Loaded {len(case_ids)} cases "
        f"({sum(y==0)} authentic / {sum(y==1)} synthetic)"
    )

    # --- Median imputation (NaN only; sentinels are real values per CFC-5) ---
    x_raw = df[FEATURE_NAMES].values.astype(float)
    col_medians_arr = np.nanmedian(x_raw, axis=0)
    x_mat = np.where(np.isnan(x_raw), col_medians_arr, x_raw)

    # --- Out-of-fold probabilities (for downstream diagnostics) ---
    console.print("[cyan][*][/cyan] Computing out-of-fold probabilities (LOOCV)...")
    oof_probs = compute_oof_probs(x_mat, y, seed=MASTER_SEED)

    # --- Train final model + bootstrap CI + importances ---
    model_path = MODELS_DIR / f"cascade_rf_v1_{variant}.joblib"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    console.print(
        "[cyan][*][/cyan] Training final model + bootstrap CI + importances..."
    )
    result = train_classifier(df, labels, seed=MASTER_SEED, model_path=model_path)

    elapsed = time.monotonic() - t0

    # --- Display results table ---
    auc = result["auc_loocv"]
    ci_low = result["ci_95_low"]
    ci_high = result["ci_95_high"]
    h1 = result["h1_classification"]
    importances = result["feature_importances"]

    table = Table(title=f"[bold]H1 Results — {variant}[/bold]", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("AUC-ROC (LOOCV)", f"{auc:.4f}")
    table.add_row("95% CI lower", f"{ci_low:.4f}")
    table.add_row("95% CI upper", f"{ci_high:.4f}")
    table.add_row("H1 classification", h1.replace("_", " ").upper())
    console.print(table)

    imp_table = Table(
        title="Feature Importances (permutation, N=100)", show_header=True
    )
    imp_table.add_column("Feature", style="cyan")
    imp_table.add_column("Importance", style="white")
    for feat, imp in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        imp_table.add_row(feat, f"{imp:.4f}")
    console.print(imp_table)

    console.print(
        f"[green][+][/green] Model saved: {model_path}  "
        f"(elapsed: {elapsed:.1f}s)"
    )

    # --- Per-variant model report (for run_scoring compatibility) ---
    col_medians_list = [float(v) for v in col_medians_arr]
    variant_report: dict[str, Any] = {
        "variant": variant,
        "auc_loocv": float(auc),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "h1_classification": h1,
        "feature_importances": {k: float(v) for k, v in importances.items()},
        "calibration_method": "isotonic",
        "col_medians": col_medians_list,
        "model_version": "cascade_rf_v1",
        "n_cases": len(case_ids),
        "n_authentic": int(sum(y == 0)),
        "n_synthetic": int(sum(y == 1)),
        "seed": MASTER_SEED,
        "loocv_n_folds": len(case_ids),
        "bootstrap_n_resamples": 10000,
        "permutation_n_repeats": 100,
    }

    report_path = MODELS_DIR / f"cascade_rf_v1_{variant}_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(_to_json_safe(variant_report), fh, indent=2)
        fh.write("\n")
    console.print(f"[green][+][/green] Variant report: {report_path}")

    # --- Build combined-report fragment (includes oof_probs) ---
    return {
        "variant": variant,
        "auc_loocv": float(auc),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "h1_classification": h1,
        "feature_importances": {k: float(v) for k, v in importances.items()},
        "calibration_method": "isotonic",
        "col_medians": col_medians_list,
        "model_path": str(model_path),
        "model_version": "cascade_rf_v1",
        "n_cases": len(case_ids),
        "n_authentic": int(sum(y == 0)),
        "n_synthetic": int(sum(y == 1)),
        "seed": MASTER_SEED,
        "loocv_n_folds": len(case_ids),
        "bootstrap_n_resamples": 10000,
        "permutation_n_repeats": 100,
        "oof_probs": [float(v) for v in oof_probs],
        "y_labels": [int(v) for v in y],
        "case_ids": case_ids,
        "elapsed_seconds": float(round(elapsed, 2)),
    }


# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------


def get_git_commit() -> str:
    """Get current git HEAD commit hash.

    Returns:
        Commit hash string, or ``"unknown"`` on failure.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).parent.parent),
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main() -> None:
    """Train classifier for both variants and write combined report."""
    overall_t0 = time.monotonic()

    console.rule("[bold magenta]CASCADE — train_classifier.py[/bold magenta]")
    console.print(
        "[dim]Results note: Results on simulated data demonstrate that the "
        "CASCADE methodology is sound in principle. They do not demonstrate "
        "that real-world deepfakes exhibit these propagation patterns at the "
        "rate the simulation assumes. Real-world validation is explicit "
        "future work.[/dim]\n"
    )

    variant_results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        vr = train_variant(variant)
        variant_results.append(vr)

    # --- Combined report ---
    report_dir = Path("cases") / "SIM-RESULTS-v0.5.0" / "training"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "training_report.json"

    combined_report: dict[str, Any] = {
        "cascade_version": "0.1.1",
        "report_schema": "training_report_v1",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "simulator_git_commit": get_git_commit(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "master_seed": MASTER_SEED,
        "beta_used": "1.4 (placeholder)",
        "variants": {vr["variant"]: vr for vr in variant_results},
    }

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(_to_json_safe(combined_report), fh, indent=2)
        fh.write("\n")

    total_elapsed = time.monotonic() - overall_t0

    # --- Final summary ---
    console.rule("[bold magenta]Summary[/bold magenta]")
    summary = Table(show_header=True)
    summary.add_column("Variant", style="cyan")
    summary.add_column("AUC-ROC", style="bold white")
    summary.add_column("95% CI", style="white")
    summary.add_column("H1 Tier", style="bold yellow")
    for vr in variant_results:
        summary.add_row(
            vr["variant"],
            f"{vr['auc_loocv']:.4f}",
            f"[{vr['ci_95_low']:.4f}, {vr['ci_95_high']:.4f}]",
            vr["h1_classification"].replace("_", " ").upper(),
        )
    console.print(summary)
    console.print(f"\n[green][+][/green] Combined report: {report_path}")
    console.print(f"[green][+][/green] Total runtime: {total_elapsed:.1f}s")
    console.print()
    console.print(
        "[dim]Results note: Results on simulated data demonstrate that the "
        "CASCADE methodology is sound in principle. They do not demonstrate "
        "that real-world deepfakes exhibit these propagation patterns at the "
        "rate the simulation assumes. Real-world validation is explicit "
        "future work.[/dim]"
    )


if __name__ == "__main__":
    main()
