"""Tests for cascade.scoring — Random Forest classifier."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from cascade.scoring import FEATURE_NAMES, classify_h1, run_scoring, train_classifier


def _make_toy_dataset(n: int = 20, seed: int = 42) -> tuple[pd.DataFrame, list[int]]:
    """Create a small synthetic dataset for training tests.

    Args:
        n: Number of samples (half authentic, half synthetic).
        seed: Random seed.

    Returns:
        Tuple of (features_df, labels).
    """
    rng = np.random.default_rng(seed)
    half = n // 2

    # Authentic: higher age, lower F5, higher F6
    auth = {
        "account_age_days": rng.lognormal(np.log(500), 0.8, half),
        "account_karma": rng.lognormal(np.log(1000), 1.0, half).astype(int),
        "subreddit_coherence": rng.uniform(0.3, 0.8, half),
        "time_to_first_crosspost_s": rng.lognormal(np.log(86400), 1.0, half),
        "first_hour_comment_velocity": (
            rng.negative_binomial(5, 0.4, half).astype(float)
        ),
        "network_distance_mean": rng.uniform(3.0, 6.0, half),
    }

    # Synthetic: lower age, higher F5, lower F6
    synth = {
        "account_age_days": rng.lognormal(np.log(30), 0.5, half),
        "account_karma": rng.lognormal(np.log(100), 0.5, half).astype(int),
        "subreddit_coherence": rng.uniform(0.0, 0.2, half),
        "time_to_first_crosspost_s": np.full(half, 604800.0),
        "first_hour_comment_velocity": (
            rng.negative_binomial(5, 0.1, half) + rng.integers(50, 150, half)
        ).astype(float),
        "network_distance_mean": rng.uniform(1.0, 2.0, half),
    }

    rows = []
    labels = []
    for i in range(half):
        row = {k: float(auth[k][i]) for k in FEATURE_NAMES}
        rows.append(row)
        labels.append(0)
    for i in range(half):
        row = {k: float(synth[k][i]) for k in FEATURE_NAMES}
        rows.append(row)
        labels.append(1)

    return pd.DataFrame(rows), labels


class TestClassifyH1:
    """Tests for H1 classification tiers."""

    def test_strong_support(self) -> None:
        """AUC 0.80, CI_low 0.65 -> strong_support."""
        assert classify_h1(0.80, 0.65) == "strong_support"

    def test_qualified_support(self) -> None:
        """AUC 0.72, CI_low 0.58 -> qualified_support."""
        assert classify_h1(0.72, 0.58) == "qualified_support"

    def test_inconclusive(self) -> None:
        """AUC 0.67, CI_low 0.52 -> inconclusive."""
        assert classify_h1(0.67, 0.52) == "inconclusive"

    def test_not_supported(self) -> None:
        """AUC 0.60, CI_low 0.45 -> not_supported."""
        assert classify_h1(0.60, 0.45) == "not_supported"

    def test_boundary_strong(self) -> None:
        """Exactly at strong_support boundary must be strong_support."""
        assert classify_h1(0.75, 0.60) == "strong_support"

    def test_boundary_qualified(self) -> None:
        """AUC 0.74 CI 0.60 -> qualified_support (not strong: auc < 0.75)."""
        assert classify_h1(0.74, 0.60) == "qualified_support"


class TestTrainClassifier:
    """Tests for train_classifier."""

    def test_returns_required_keys(self, tmp_path: Path) -> None:
        """Training report must contain all required keys."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        report = train_classifier(
            df, labels, seed=42, model_path=tmp_path / "model.joblib"
        )
        required = [
            "auc_loocv",
            "ci_95_low",
            "ci_95_high",
            "feature_importances",
            "model_path",
            "calibration_method",
            "h1_classification",
        ]
        for key in required:
            assert key in report, f"Missing key: {key}"

    def test_model_file_written(self, tmp_path: Path) -> None:
        """Model joblib file must be written."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        model_path = tmp_path / "model.joblib"
        train_classifier(df, labels, seed=42, model_path=model_path)
        assert model_path.exists()

    def test_auc_in_valid_range(self, tmp_path: Path) -> None:
        """AUC must be in [0.0, 1.0]."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        report = train_classifier(df, labels, seed=42, model_path=tmp_path / "m.joblib")
        assert 0.0 <= report["auc_loocv"] <= 1.0

    def test_ci_ordered(self, tmp_path: Path) -> None:
        """CI lower bound must be <= upper bound."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        report = train_classifier(df, labels, seed=42, model_path=tmp_path / "m.joblib")
        assert report["ci_95_low"] <= report["ci_95_high"]

    def test_feature_importances_all_features(self, tmp_path: Path) -> None:
        """feature_importances must contain all six feature names."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        report = train_classifier(df, labels, seed=42, model_path=tmp_path / "m.joblib")
        for name in FEATURE_NAMES:
            assert name in report["feature_importances"]

    def test_seed_determinism(self, tmp_path: Path) -> None:
        """Same seed must produce same AUC."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        r1 = train_classifier(df, labels, seed=7, model_path=tmp_path / "m1.joblib")
        r2 = train_classifier(df, labels, seed=7, model_path=tmp_path / "m2.joblib")
        assert r1["auc_loocv"] == r2["auc_loocv"]

    def test_h1_classification_is_valid_string(self, tmp_path: Path) -> None:
        """h1_classification must be one of the four valid tier strings."""
        df, labels = _make_toy_dataset(n=10, seed=42)
        report = train_classifier(df, labels, seed=42, model_path=tmp_path / "m.joblib")
        valid = {"strong_support", "qualified_support", "inconclusive", "not_supported"}
        assert report["h1_classification"] in valid


# ---------------------------------------------------------------------------
# Helpers for run_scoring audit tests
# ---------------------------------------------------------------------------


def _make_toy_features() -> dict[str, float]:
    """Return a minimal feature dict for run_scoring."""
    return {
        "case_id": "CASE-TEST",
        "account_age_days": 365.0,
        "account_karma": 1000.0,
        "subreddit_coherence": 0.5,
        "time_to_first_crosspost_s": 86400.0,
        "first_hour_comment_velocity": 5.0,
        "network_distance_mean": 3.0,
    }


def _train_and_save_model(tmp_path: Path) -> tuple[Path, Path]:
    """Train a small model and save it; return (model_path, report_path)."""
    df, labels = _make_toy_dataset(n=10, seed=42)
    model_path = tmp_path / "cascade_rf_v1_hybrid.joblib"
    report = train_classifier(df, labels, seed=42, model_path=model_path)
    report["model_version"] = "cascade_rf_v1_test"
    # Add col_medians required by run_scoring for NaN imputation
    col_medians = df[FEATURE_NAMES].median().tolist()
    report["col_medians"] = col_medians
    report_path = tmp_path / "cascade_rf_v1_hybrid_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh)
    return model_path, report_path


class TestRunScoringAuditFields:
    """End-to-end tests: run_scoring writes score fields to audit.jsonl."""

    def test_placeholder_audit_has_only_path_and_sha256(self, tmp_path: Path) -> None:
        """When no model exists, score.complete output must have path+sha256 only."""
        (tmp_path / "artefacts").mkdir()
        audit_path = tmp_path / "audit.jsonl"

        run_scoring(tmp_path, "CASE-TEST", audit_path, seed=42, features=None)

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "score.complete")
        out = complete["outputs"][0]

        assert "path" in out
        assert "sha256" in out
        # Rich fields must NOT be present in placeholder
        assert "probability_synthetic" not in out
        assert "confidence_interval_95" not in out
        assert "top_feature_importances" not in out

    def test_real_model_audit_has_probability_synthetic(self, tmp_path: Path) -> None:
        """With a trained model, score.complete must include probability_synthetic."""
        (tmp_path / "artefacts").mkdir()
        model_path, report_path = _train_and_save_model(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        with mock.patch("cascade.scoring.MODELS_DIR", tmp_path):
            run_scoring(
                tmp_path,
                "CASE-TEST",
                audit_path,
                seed=42,
                features=_make_toy_features(),
            )

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "score.complete")
        out = complete["outputs"][0]

        assert "probability_synthetic" in out
        assert isinstance(out["probability_synthetic"], float)
        prob = out["probability_synthetic"]
        assert 0.0 <= prob <= 1.0

    def test_real_model_audit_has_calibration_method(self, tmp_path: Path) -> None:
        """With a trained model, score.complete must include calibration_method."""
        (tmp_path / "artefacts").mkdir()
        _train_and_save_model(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        with mock.patch("cascade.scoring.MODELS_DIR", tmp_path):
            run_scoring(
                tmp_path,
                "CASE-TEST",
                audit_path,
                seed=42,
                features=_make_toy_features(),
            )

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "score.complete")
        out = complete["outputs"][0]

        assert "calibration_method" in out
        assert out["calibration_method"] == "isotonic"

    def test_real_model_audit_has_model_version(self, tmp_path: Path) -> None:
        """With a trained model, score.complete must include model_version."""
        (tmp_path / "artefacts").mkdir()
        _train_and_save_model(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        with mock.patch("cascade.scoring.MODELS_DIR", tmp_path):
            run_scoring(
                tmp_path,
                "CASE-TEST",
                audit_path,
                seed=42,
                features=_make_toy_features(),
            )

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "score.complete")
        out = complete["outputs"][0]

        assert "model_version" in out
        assert isinstance(out["model_version"], str)

    def test_real_model_audit_has_confidence_interval_95(self, tmp_path: Path) -> None:
        """With a trained model and report, score.complete must include CI bounds."""
        (tmp_path / "artefacts").mkdir()
        _train_and_save_model(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        with mock.patch("cascade.scoring.MODELS_DIR", tmp_path):
            run_scoring(
                tmp_path,
                "CASE-TEST",
                audit_path,
                seed=42,
                features=_make_toy_features(),
            )

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "score.complete")
        out = complete["outputs"][0]

        assert "confidence_interval_95" in out
        ci = out["confidence_interval_95"]
        assert len(ci) == 2
        assert ci[0] <= ci[1]

    def test_real_model_audit_has_top_feature_importances(self, tmp_path: Path) -> None:
        """With a trained model, score.complete must include top_feature_importances."""
        (tmp_path / "artefacts").mkdir()
        _train_and_save_model(tmp_path)
        audit_path = tmp_path / "audit.jsonl"

        with mock.patch("cascade.scoring.MODELS_DIR", tmp_path):
            run_scoring(
                tmp_path,
                "CASE-TEST",
                audit_path,
                seed=42,
                features=_make_toy_features(),
            )

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "score.complete")
        out = complete["outputs"][0]

        assert "top_feature_importances" in out
        tfi = out["top_feature_importances"]
        assert isinstance(tfi, dict)
        assert len(tfi) <= 3
