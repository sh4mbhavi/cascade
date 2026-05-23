"""Stage 4: Random Forest classifier with calibration and LOOCV.

Trains a calibrated Random Forest on the 60-item simulated dataset.
Evaluates via Leave-One-Out cross-validation. Provides permutation
feature importance with bootstrap CI.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

import joblib
import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut

from cascade import audit as audit_mod
from cascade.config import MODELS_DIR, TERMINAL_WIDTH
from cascade.manifest import sha256_file

console = Console()

FEATURE_NAMES: list[str] = [
    "account_age_days",
    "account_karma",
    "subreddit_coherence",
    "time_to_first_crosspost_s",
    "first_hour_comment_velocity",
    "network_distance_mean",
]


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


# ---------------------------------------------------------------------------
# H1 classification
# ---------------------------------------------------------------------------


def classify_h1(auc: float, ci_low: float) -> str:
    """Classify the H1 hypothesis result into one of four support tiers.

    Args:
        auc: Point estimate AUC-ROC from LOOCV.
        ci_low: Lower bound of 95% bootstrap CI.

    Returns:
        One of: ``"strong_support"``, ``"qualified_support"``,
        ``"inconclusive"``, ``"not_supported"``.
    """
    if auc >= 0.75 and ci_low >= 0.60:
        return "strong_support"
    elif auc >= 0.70 and ci_low >= 0.55:
        return "qualified_support"
    elif auc >= 0.65 and ci_low >= 0.50:
        return "inconclusive"
    else:
        return "not_supported"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_classifier(
    features_df: pd.DataFrame,
    labels: list[int],
    seed: int,
    model_path: Path,
) -> dict[str, Any]:
    """Train a calibrated Random Forest and evaluate via LOOCV.

    Steps:
        1. LOOCV: for each fold, train RF + isotonic calibration, predict held-out.
        2. Compute AUC-ROC from out-of-fold probabilities.
        3. Bootstrap CI on AUC (10 000 resamples).
        4. Train final model on all data.
        5. Compute permutation feature importances (100 repeats).
        6. Save model to model_path.

    Args:
        features_df: DataFrame with columns matching FEATURE_NAMES. May contain
            NaN values (treated as missingness; imputed with column median).
        labels: Binary labels (1=synthetic, 0=authentic), same length as df.
        seed: Random seed for RF and bootstrap.
        model_path: Path to write the trained model (joblib format).

    Returns:
        Training report dict with keys: auc_loocv, ci_95_low, ci_95_high,
        feature_importances, model_path, calibration_method, h1_classification.
    """
    x_raw = features_df[FEATURE_NAMES].values.astype(float)
    y = np.array(labels)

    # Median imputation for NaN (sentinel values are real, NaN is missingness)
    col_medians = np.nanmedian(x_raw, axis=0)
    x_mat = np.where(np.isnan(x_raw), col_medians, x_raw)

    # LOOCV
    loo = LeaveOneOut()
    oof_probs = np.zeros(len(y))
    for train_idx, test_idx in loo.split(x_mat):
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
        cal = CalibratedClassifierCV(rf, method="isotonic", cv=3)
        cal.fit(x_mat[train_idx], y[train_idx])
        oof_probs[test_idx] = cal.predict_proba(x_mat[test_idx])[:, 1]

    auc = float(roc_auc_score(y, oof_probs))

    # Bootstrap CI on AUC (10 000 resamples)
    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    for _ in range(10000):
        idx = rng.choice(len(y), size=len(y), replace=True)
        try:
            boot_aucs.append(float(roc_auc_score(y[idx], oof_probs[idx])))
        except ValueError:
            pass
    ci_low = float(np.percentile(boot_aucs, 2.5))
    ci_high = float(np.percentile(boot_aucs, 97.5))

    # Final model on all data
    rf_final = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    cal_final = CalibratedClassifierCV(rf_final, method="isotonic", cv=3)
    cal_final.fit(x_mat, y)

    # Permutation importance
    perm = permutation_importance(
        cal_final, x_mat, y, n_repeats=100, random_state=seed, n_jobs=1
    )
    importances = {
        FEATURE_NAMES[i]: float(perm.importances_mean[i])
        for i in range(len(FEATURE_NAMES))
    }

    # Save model
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cal_final, model_path)

    h1 = classify_h1(auc, ci_low)

    return {
        "auc_loocv": auc,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "feature_importances": importances,
        "model_path": str(model_path),
        "calibration_method": "isotonic",
        "h1_classification": h1,
    }


# ---------------------------------------------------------------------------
# Single-case scoring
# ---------------------------------------------------------------------------


def _write_placeholder_score(
    case_dir: Path,
    case_id: str,
    audit_path: Path,
    seed: int,
) -> ScoreResult:
    """Write a placeholder score.json when no model is available.

    Args:
        case_dir: Path to case directory.
        case_id: Case identifier string.
        audit_path: Path to ``audit.jsonl``.
        seed: Random seed.

    Returns:
        :class:`ScoreResult` with None fields.
    """
    score_data: dict[str, Any] = {
        "probability_synthetic": None,
        "confidence_interval_95": None,
        "feature_importance": None,
        "model_version": None,
        "calibration_method": None,
        "note": "Model not trained — run scripts/make_dataset.py first",
    }

    artefacts_dir = case_dir / "artefacts"
    artefacts_dir.mkdir(exist_ok=True)
    score_path = artefacts_dir / "score.json"

    with open(score_path, "w", encoding="utf-8") as fh:
        json.dump(score_data, fh, indent=2)
        fh.write("\n")

    rel_score = score_path.relative_to(case_dir).as_posix()
    score_hash = sha256_file(score_path)

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="score",
            event="score.complete",
            operation="score placeholder written (no trained model)",
            inputs=["artefacts/features.csv"],
            outputs=[{"path": rel_score, "sha256": score_hash}],
            seed=seed,
        ),
    )

    return ScoreResult(
        probability_synthetic=None,
        confidence_interval_95=None,
        feature_importance=None,
        model_version=None,
        calibration_method=None,
        score_path=rel_score,
    )


# ---------------------------------------------------------------------------
# Pipeline stage
# ---------------------------------------------------------------------------


class ScoreResult(TypedDict):
    """Output of Stage 4."""

    probability_synthetic: float | None
    confidence_interval_95: tuple[float, float] | None
    feature_importance: dict[str, float] | None
    model_version: str | None
    calibration_method: str | None
    score_path: str


def run_scoring(
    case_dir: Path,
    case_id: str,
    audit_path: Path,
    seed: int,
    features: dict[str, Any] | None = None,
) -> ScoreResult:
    """Run Stage 4: score a case using the trained classifier.

    If the trained model is not found, writes a placeholder score.json.

    Args:
        case_dir: Path to case directory.
        case_id: Case identifier string.
        audit_path: Path to ``audit.jsonl``.
        seed: Random seed for this run.
        features: Feature dict from Stage 3 (optional; used if model exists).

    Returns:
        :class:`ScoreResult` with score values and path to score JSON.
    """
    t0 = time.monotonic()
    console.print(_rule("─── STAGE 4: Score "))

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="score",
            event="score.begin",
            operation="begin classification",
            inputs=[],
            outputs=[],
            seed=seed,
        ),
    )

    model_path = MODELS_DIR / "cascade_rf_v1_hybrid.joblib"
    report_path = MODELS_DIR / "cascade_rf_v1_hybrid_report.json"

    if not model_path.exists() or features is None:
        console.print(
            "[#E8A0BF][*][/#E8A0BF] Predicting:  "
            "         [dim]no model — placeholder[/dim]"
        )
        result = _write_placeholder_score(case_dir, case_id, audit_path, seed)
        console.print("[green][+][/green] Audit entry written:  score.complete")
        elapsed = time.monotonic() - t0
        console.print(_rule(f"─── STAGE 4 complete ({elapsed:.2f}s) "))
        console.print()
        return result

    # Load model and score
    try:
        model = joblib.load(model_path)
        feature_row = {k: features.get(k) for k in FEATURE_NAMES}
        x_raw = np.array([[feature_row.get(k) for k in FEATURE_NAMES]], dtype=float)

        # Median imputation for NaN
        if report_path.exists():
            rpt = json.loads(report_path.read_text(encoding="utf-8"))
            col_medians = rpt.get("col_medians", [0.0] * len(FEATURE_NAMES))
        else:
            col_medians = [0.0] * len(FEATURE_NAMES)

        x_mat = np.where(np.isnan(x_raw), np.array(col_medians), x_raw)

        prob = float(model.predict_proba(x_mat)[0, 1])

        ci: tuple[float, float] | None = None
        top_importances: dict[str, float] = {}
        model_version: str | None = None
        if report_path.exists():
            rpt = json.loads(report_path.read_text(encoding="utf-8"))
            ci_low = rpt.get("ci_95_low")
            ci_high = rpt.get("ci_95_high")
            if ci_low is not None and ci_high is not None:
                ci = (float(ci_low), float(ci_high))
            fi: dict[str, float] = rpt.get("feature_importances", {})
            top_importances = dict(
                sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]
            )
            model_version = rpt.get("model_version")

    except Exception as exc:
        console.print(f"[yellow][!] Scoring failed: {exc}, using placeholder[/yellow]")
        result = _write_placeholder_score(case_dir, case_id, audit_path, seed)
        elapsed = time.monotonic() - t0
        console.print(_rule(f"─── STAGE 4 complete ({elapsed:.2f}s) "))
        console.print()
        return result

    console.print(f"[#E8A0BF][*][/#E8A0BF] P(synthetic):         [dim]{prob:.4f}[/dim]")

    score_data: dict[str, Any] = {
        "probability_synthetic": prob,
        "confidence_interval_95": list(ci) if ci else None,
        "feature_importance": top_importances,
        "model_version": model_version or "cascade_rf_v1",
        "calibration_method": "isotonic",
    }

    artefacts_dir = case_dir / "artefacts"
    artefacts_dir.mkdir(exist_ok=True)
    score_path = artefacts_dir / "score.json"

    with open(score_path, "w", encoding="utf-8") as fh:
        json.dump(score_data, fh, indent=2)
        fh.write("\n")

    rel_score = score_path.relative_to(case_dir).as_posix()
    score_hash = sha256_file(score_path)

    output: audit_mod.AuditOutput = {
        "path": rel_score,
        "sha256": score_hash,
        "probability_synthetic": prob,
        "calibration_method": "isotonic",
        "model_version": model_version or "cascade_rf_v1",
    }
    if ci:
        output["confidence_interval_95"] = ci
    if top_importances:
        output["top_feature_importances"] = top_importances

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="score",
            event="score.complete",
            operation="score written",
            inputs=["artefacts/features.csv"],
            outputs=[output],
            seed=seed,
        ),
    )

    console.print(
        f"[green][+][/green] Score written:        [dim]{score_path.name}[/dim]"
    )
    console.print("[green][+][/green] Audit entry written:  score.complete")
    elapsed = time.monotonic() - t0
    console.print(_rule(f"─── STAGE 4 complete ({elapsed:.2f}s) "))
    console.print()

    return ScoreResult(
        probability_synthetic=prob,
        confidence_interval_95=ci,
        feature_importance=top_importances,
        model_version=model_version or "cascade_rf_v1",
        calibration_method="isotonic",
        score_path=rel_score,
    )
