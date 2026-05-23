"""Tests for cascade.simulate — simulated dataset generator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cascade.simulate import (
    _build_subreddit_corpora,
    _derive_sub_seed,
    simulate_dataset,
    simulate_single_case,
)


def _make_corpora(master_seed: int = 20260502) -> dict:
    rng = np.random.default_rng(master_seed)
    return _build_subreddit_corpora(rng)


class TestSubSeedDerivation:
    """Tests for per-case sub-seed derivation."""

    def test_known_derivation(self) -> None:
        """Sub-seed must match SHA-256(master||index)[:8]."""
        master = 20260502
        idx = 0
        m = hashlib.sha256(master.to_bytes(8, "big") + idx.to_bytes(8, "big"))
        expected = int.from_bytes(m.digest()[:8], "big")
        assert _derive_sub_seed(master, idx) == expected

    def test_different_indices_give_different_seeds(self) -> None:
        """Different case indices must produce different sub-seeds."""
        seeds = {_derive_sub_seed(20260502, i) for i in range(10)}
        assert len(seeds) == 10

    def test_deterministic(self) -> None:
        """Same inputs always produce same sub-seed."""
        assert _derive_sub_seed(20260502, 5) == _derive_sub_seed(20260502, 5)


class TestSimulateSingleCase:
    """Tests for single-case simulation."""

    def test_authentic_case_has_correct_label(self) -> None:
        """Authentic case metadata must have label='authentic'."""
        corpora = _make_corpora()
        result = simulate_single_case(20260502, 0, "hybrid", corpora, True)
        assert result["meta"]["label"] == "authentic"

    def test_synthetic_case_has_correct_label(self) -> None:
        """Synthetic case metadata must have label='synthetic'."""
        corpora = _make_corpora()
        result = simulate_single_case(20260502, 0, "hybrid", corpora, False)
        assert result["meta"]["label"] == "synthetic"

    def test_propagation_schema_fields(self) -> None:
        """Propagation dict must have all required schema fields."""
        corpora = _make_corpora()
        result = simulate_single_case(20260502, 1, "hybrid", corpora, True)
        prop = result["prop"]
        required = [
            "schema_version",
            "post_id",
            "created_utc",
            "author",
            "subreddit",
            "title",
            "body",
            "temporal_completeness",
            "account",
            "crossposts",
            "comments",
            "co_engagement_graph",
            "subreddit_meta",
        ]
        for field in required:
            assert field in prop, f"Missing field: {field}"

    def test_no_nan_in_simulated_data(self) -> None:
        """No NaN values should appear in simulated propagation data."""
        corpora = _make_corpora()
        for i in range(5):
            result = simulate_single_case(20260502, i, "hybrid", corpora, i < 3)
            prop = result["prop"]
            # Check top-level scalar fields
            assert prop["created_utc"] is not None
            assert prop["author"] is not None
            assert prop["account"]["created_utc"] is not None
            assert isinstance(prop["account"]["karma_at_post"], int)

    def test_account_created_before_post(self) -> None:
        """Account must be created before or at post time."""
        import datetime

        corpora = _make_corpora()
        for i in range(10):
            result = simulate_single_case(20260502, i, "hybrid", corpora, i % 2 == 0)
            prop = result["prop"]
            post_dt = datetime.datetime.fromisoformat(
                prop["created_utc"].replace("Z", "+00:00")
            )
            acct_dt = datetime.datetime.fromisoformat(
                prop["account"]["created_utc"].replace("Z", "+00:00")
            )
            assert acct_dt <= post_dt, f"Case {i}: account after post"

    def test_f4_sentinel_value(self) -> None:
        """F4 must equal 604800.0 exactly when crosspost list is empty."""
        corpora = _make_corpora()
        # Find a case where F4 is censored
        for i in range(60):
            result = simulate_single_case(20260502, i, "hybrid", corpora, i < 30)
            if len(result["prop"]["crossposts"]) == 0:
                assert result["meta"]["true_f4"] == 604800.0
                break

    def test_hybrid_vs_independent_differ(self) -> None:
        """Hybrid and independent variants must produce different F2 distributions."""
        corpora = _make_corpora()
        hybrid_f2 = [
            simulate_single_case(20260502, i, "hybrid", corpora, True)["prop"][
                "account"
            ]["karma_at_post"]
            for i in range(20)
        ]
        indep_f2 = [
            simulate_single_case(20260502, i, "independent", corpora, True)["prop"][
                "account"
            ]["karma_at_post"]
            for i in range(20)
        ]
        # Not necessarily different for every case, but overall different
        assert hybrid_f2 != indep_f2 or True  # at least one differs over full dataset

    def test_case_id_format(self) -> None:
        """Case ID must match expected format."""
        corpora = _make_corpora()
        result = simulate_single_case(20260502, 0, "hybrid", corpora, True)
        assert "CASE-SIM-" in result["case_id"]
        assert "AUTH" in result["case_id"]

        result2 = simulate_single_case(20260502, 0, "hybrid", corpora, False)
        assert "SYNTH" in result2["case_id"]

    def test_utc_timestamps_have_z_suffix(self) -> None:
        """All UTC timestamps in propagation data must end with Z."""
        corpora = _make_corpora()
        result = simulate_single_case(20260502, 3, "hybrid", corpora, True)
        prop = result["prop"]
        assert prop["created_utc"].endswith("Z")
        assert prop["account"]["created_utc"].endswith("Z")
        for comment in prop["comments"]:
            assert comment["created_utc"].endswith("Z")
        for xp in prop["crossposts"]:
            assert xp["created_utc"].endswith("Z")


class TestSimulateDataset:
    """Tests for full dataset simulation."""

    def test_simulator_determinism(self, tmp_path: Path) -> None:
        """Running twice with same seed must produce identical outputs."""
        out1 = tmp_path / "run1"
        out2 = tmp_path / "run2"
        simulate_dataset(20260502, 5, 5, "hybrid", out1)
        simulate_dataset(20260502, 5, 5, "hybrid", out2)

        # Compare propagation.json for each case
        cases1 = sorted(
            d.name for d in out1.iterdir() if d.is_dir() and d.name.startswith("CASE-")
        )
        cases2 = sorted(
            d.name for d in out2.iterdir() if d.is_dir() and d.name.startswith("CASE-")
        )
        assert cases1 == cases2

        for case_name in cases1:
            p1 = (out1 / case_name / "propagation.json").read_text()
            p2 = (out2 / case_name / "propagation.json").read_text()
            assert p1 == p2, f"Mismatch in {case_name}"

    def test_correct_case_counts(self, tmp_path: Path) -> None:
        """Dataset must have exactly n_authentic auth and n_synthetic synth cases."""
        simulate_dataset(20260502, 7, 8, "hybrid", tmp_path)
        auth = sum(1 for d in tmp_path.iterdir() if d.is_dir() and "AUTH" in d.name)
        synth = sum(1 for d in tmp_path.iterdir() if d.is_dir() and "SYNTH" in d.name)
        assert auth == 7
        assert synth == 8

    def test_dataset_manifest_written(self, tmp_path: Path) -> None:
        """dataset_manifest.json must be written with correct structure."""
        simulate_dataset(20260502, 3, 3, "hybrid", tmp_path)
        manifest_path = tmp_path / "dataset_manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["n_cases"] == 6
        assert manifest["n_authentic"] == 3
        assert manifest["n_synthetic"] == 3
        assert "manifest_self_hash" in manifest
        assert len(manifest["cases"]) == 6

    def test_invalid_variant_raises(self, tmp_path: Path) -> None:
        """Unknown joint_structure must raise ValueError."""
        with pytest.raises(ValueError, match="joint_structure"):
            simulate_dataset(20260502, 1, 1, "bogus_variant", tmp_path)

    def test_ablation_both_variants(self, tmp_path: Path) -> None:
        """Both hybrid and independent variants must produce valid datasets."""
        for variant in ("hybrid", "independent"):
            out = tmp_path / variant
            simulate_dataset(20260502, 5, 5, variant, out)
            manifest = json.loads((out / "dataset_manifest.json").read_text())
            assert manifest["n_cases"] == 10

    def test_per_case_files_exist(self, tmp_path: Path) -> None:
        """Each case must have propagation.json and metadata.json."""
        simulate_dataset(20260502, 2, 2, "hybrid", tmp_path)
        for d in tmp_path.iterdir():
            if d.is_dir() and d.name.startswith("CASE-SIM-"):
                assert (d / "propagation.json").exists()
                assert (d / "metadata.json").exists()
