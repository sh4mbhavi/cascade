"""Tests for cascade.features — six-feature extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from cascade.config import F3_SENTINEL, F4_SENTINEL, F6_SENTINEL
from cascade.features import (
    DataIntegrityError,
    compute_f3,
    compute_f4,
    compute_f5,
    compute_f6,
    extract_features,
    preprocess,
    run_features,
)

# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------


def _make_prop(
    post_utc: str = "2025-06-15T14:23:00Z",
    acct_utc: str = "2024-01-20T00:00:00Z",
    karma: int = 1205,
    subreddit: str = "science",
    is_default: bool = False,
    title: str = "research study data findings",
    body: str = "",
    crossposts: list[Any] | None = None,
    comments: list[Any] | None = None,
    co_graph: dict[str, Any] | None = None,
    temporal_completeness: bool = True,
    desc: str = "science research study data",
    top50: list[str] | None = None,
) -> dict[str, Any]:
    """Build a minimal propagation dict for testing."""
    return {
        "schema_version": "1.0",
        "post_id": "test_post_001",
        "created_utc": post_utc,
        "author": "u_test_author",
        "subreddit": subreddit,
        "title": title,
        "body": body,
        "temporal_completeness": temporal_completeness,
        "account": {
            "created_utc": acct_utc,
            "karma_at_post": karma,
        },
        "crossposts": crossposts or [],
        "comments": comments or [],
        "co_engagement_graph": co_graph or {"nodes": [], "edges": []},
        "subreddit_meta": {
            "is_default": is_default,
            "description": desc,
            "frozen_top50_titles": top50 or ["research data study"] * 20,
        },
    }


class TestPreprocess:
    """Tests for text preprocessing."""

    def test_lowercase(self) -> None:
        """Preprocess must lowercase all text."""
        result = preprocess("SCIENCE Research")
        assert result == result.lower()

    def test_removes_punctuation(self) -> None:
        """Preprocess must strip punctuation."""
        result = preprocess("hello, world!")
        assert "," not in result
        assert "!" not in result

    def test_removes_stop_words(self) -> None:
        """Common stop words must be removed."""
        result = preprocess("this is a test of the system")
        assert "is" not in result.split()
        assert "the" not in result.split()

    def test_empty_input(self) -> None:
        """Empty input must return empty string."""
        assert preprocess("") == ""


class TestF1:
    """Tests for F1 computation (via extract_features)."""

    def test_basic_f1(self) -> None:
        """F1 must equal (post - account) / 86400 in days."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            acct_utc="2024-01-20T00:00:00Z",
        )
        vals, _ = extract_features(prop, nx.DiGraph())
        # (2025-06-15 14:23) - (2024-01-20 00:00) in days
        import datetime

        t_post = datetime.datetime(2025, 6, 15, 14, 23, 0, tzinfo=datetime.UTC)
        t_acct = datetime.datetime(2024, 1, 20, 0, 0, 0, tzinfo=datetime.UTC)
        expected = (t_post - t_acct).total_seconds() / 86400.0
        assert abs(vals["account_age_days"] - expected) < 0.001

    def test_equal_timestamps_returns_zero(self) -> None:
        """Equal post and account timestamps must return 0.0."""
        prop = _make_prop(
            post_utc="2025-01-01T00:00:00Z",
            acct_utc="2025-01-01T00:00:00Z",
        )
        vals, _ = extract_features(prop, nx.DiGraph())
        assert vals["account_age_days"] == 0.0

    def test_account_after_post_raises(self) -> None:
        """Account created after post must raise DataIntegrityError."""
        prop = _make_prop(
            post_utc="2024-01-01T00:00:00Z",
            acct_utc="2025-01-01T00:00:00Z",
        )
        with pytest.raises(DataIntegrityError):
            extract_features(prop, nx.DiGraph())

    def test_missing_timestamp_raises(self) -> None:
        """Missing account.created_utc must raise DataIntegrityError."""
        prop = _make_prop()
        del prop["account"]["created_utc"]
        with pytest.raises(DataIntegrityError):
            extract_features(prop, nx.DiGraph())


class TestF2:
    """Tests for F2 computation."""

    def test_karma_returned_as_float(self) -> None:
        """Karma must be returned as float."""
        prop = _make_prop(karma=5000)
        vals, _ = extract_features(prop, nx.DiGraph())
        assert vals["account_karma"] == 5000.0

    def test_negative_karma_returned_as_is(self) -> None:
        """Negative karma must be returned unchanged."""
        prop = _make_prop(karma=-42)
        vals, _ = extract_features(prop, nx.DiGraph())
        assert vals["account_karma"] == -42.0

    def test_missing_karma_raises(self) -> None:
        """Missing karma_at_post must raise DataIntegrityError."""
        prop = _make_prop()
        del prop["account"]["karma_at_post"]
        with pytest.raises(DataIntegrityError):
            extract_features(prop, nx.DiGraph())


class TestF3:
    """Tests for F3 sentinel and computation."""

    def test_default_subreddit_returns_sentinel(self) -> None:
        """Default subreddit must return F3 sentinel -1.0."""
        prop = _make_prop(subreddit="funny", is_default=True)
        val, sentinel = compute_f3(prop)
        assert val == F3_SENTINEL
        assert sentinel is True

    def test_default_subreddit_by_name(self) -> None:
        """Subreddit in exclusion list must return sentinel even if is_default=False."""
        prop = _make_prop(subreddit="AskReddit", is_default=False)
        val, sentinel = compute_f3(prop)
        assert val == F3_SENTINEL
        assert sentinel is True

    def test_topical_subreddit_returns_similarity(self) -> None:
        """Topical subreddit with matching title must return positive similarity."""
        prop = _make_prop(
            subreddit="science",
            is_default=False,
            title="research experiment data findings hypothesis",
            desc="science research study data experiment",
            top50=["research experiment study data findings"] * 20,
        )
        val, sentinel = compute_f3(prop)
        assert not sentinel
        assert 0.0 <= val <= 1.0

    def test_empty_title_raises(self) -> None:
        """Empty post title must raise DataIntegrityError."""
        prop = _make_prop(subreddit="science", is_default=False, title="")
        with pytest.raises(DataIntegrityError, match="title"):
            compute_f3(prop)

    def test_f3_range(self) -> None:
        """F3 score must be in [0.0, 1.0] for non-sentinel cases."""
        prop = _make_prop(
            subreddit="science",
            is_default=False,
            title="random unrelated words here for testing",
        )
        val, sentinel = compute_f3(prop)
        if not sentinel:
            assert 0.0 <= val <= 1.0


class TestF4:
    """Tests for F4 crosspost computation."""

    def test_no_crossposts_returns_sentinel(self) -> None:
        """No crossposts must return F4 sentinel 604800.0."""
        prop = _make_prop(crossposts=[])
        val, sentinel = compute_f4(prop)
        assert val == F4_SENTINEL
        assert sentinel is True

    def test_bot_crosspost_excluded(self) -> None:
        """Crosspost from known bot must be excluded."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            crossposts=[
                {
                    "id": "xp_1",
                    "original_post_id": "test",
                    "created_utc": "2025-06-16T08:15:00Z",
                    "author": "AutoModerator",
                    "subreddit": "worldnews",
                    "is_bot": False,
                }
            ],
        )
        val, sentinel = compute_f4(prop)
        assert val == F4_SENTINEL  # bot excluded, no valid crosspost

    def test_valid_crosspost_returns_delta(self) -> None:
        """Valid crosspost must return seconds delta."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            crossposts=[
                {
                    "id": "xp_1",
                    "original_post_id": "test",
                    "created_utc": "2025-06-16T14:23:00Z",
                    "author": "real_user",
                    "subreddit": "worldnews",
                    "is_bot": False,
                }
            ],
        )
        val, sentinel = compute_f4(prop)
        assert abs(val - 86400.0) < 1.0  # 24 hours
        assert not sentinel

    def test_crosspost_predates_post_raises(self) -> None:
        """Crosspost before post must raise DataIntegrityError."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            crossposts=[
                {
                    "id": "xp_1",
                    "original_post_id": "test",
                    "created_utc": "2025-06-14T08:00:00Z",
                    "author": "real_user",
                    "subreddit": "worldnews",
                    "is_bot": False,
                }
            ],
        )
        with pytest.raises(DataIntegrityError):
            compute_f4(prop)

    def test_crosspost_capped_at_window(self) -> None:
        """Crosspost beyond 7 days must be capped at 604800.0."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            crossposts=[
                {
                    "id": "xp_1",
                    "original_post_id": "test",
                    "created_utc": "2025-06-30T14:23:00Z",  # 15 days later
                    "author": "real_user",
                    "subreddit": "worldnews",
                    "is_bot": False,
                }
            ],
        )
        val, sentinel = compute_f4(prop)
        assert val == F4_SENTINEL
        assert sentinel is True


class TestF5:
    """Tests for F5 comment velocity."""

    def test_no_comments_returns_zero(self) -> None:
        """No comments within first hour returns 0.0."""
        prop = _make_prop(comments=[])
        assert compute_f5(prop) == 0.0

    def test_temporal_completeness_false_returns_nan(self) -> None:
        """temporal_completeness=False must return NaN."""
        import math

        prop = _make_prop(temporal_completeness=False)
        assert math.isnan(compute_f5(prop))

    def test_counts_active_comments_only(self) -> None:
        """Deleted and removed comments must not be counted."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            comments=[
                {
                    "id": "c1",
                    "created_utc": "2025-06-15T14:30:00Z",
                    "author": "u1",
                    "status": "active",
                },
                {
                    "id": "c2",
                    "created_utc": "2025-06-15T14:35:00Z",
                    "author": "u2",
                    "status": "deleted",
                },
                {
                    "id": "c3",
                    "created_utc": "2025-06-15T14:40:00Z",
                    "author": "u3",
                    "status": "removed",
                },
            ],
        )
        assert compute_f5(prop) == 1.0

    def test_only_counts_within_window(self) -> None:
        """Comments after first hour must not be counted."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            comments=[
                {
                    "id": "c1",
                    "created_utc": "2025-06-15T14:30:00Z",
                    "author": "u1",
                    "status": "active",
                },
                {
                    "id": "c2",
                    "created_utc": "2025-06-15T16:00:00Z",  # > 1 hour later
                    "author": "u2",
                    "status": "active",
                },
            ],
        )
        assert compute_f5(prop) == 1.0


class TestF6:
    """Tests for F6 network distance."""

    def test_fewer_than_three_engagers_returns_sentinel(self) -> None:
        """Fewer than 3 distinct non-OP engagers returns F6 sentinel 999.0."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            comments=[
                {
                    "id": "c1",
                    "created_utc": "2025-06-15T14:30:00Z",
                    "author": "u1",
                    "status": "active",
                },
                {
                    "id": "c2",
                    "created_utc": "2025-06-15T14:35:00Z",
                    "author": "u2",
                    "status": "active",
                },
            ],
        )
        val, sentinel = compute_f6(prop, nx.DiGraph())
        assert val == F6_SENTINEL
        assert sentinel is True

    def test_disconnected_nodes_return_sentinel(self) -> None:
        """Three disconnected engagers must return F6 sentinel."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            comments=[
                {
                    "id": f"c{i}",
                    "created_utc": f"2025-06-15T14:3{i}:00Z",
                    "author": f"u{i}",
                    "status": "active",
                }
                for i in range(3)
            ],
            co_graph={"nodes": ["u0", "u1", "u2"], "edges": []},
        )
        val, sentinel = compute_f6(prop, nx.DiGraph())
        assert val == F6_SENTINEL
        assert sentinel is True

    def test_connected_nodes_return_distance(self) -> None:
        """Connected engagers must return finite mean distance."""
        prop = _make_prop(
            post_utc="2025-06-15T14:23:00Z",
            comments=[
                {
                    "id": f"c{i}",
                    "created_utc": f"2025-06-15T14:3{i}:00Z",
                    "author": f"u{i}",
                    "status": "active",
                }
                for i in range(3)
            ],
            co_graph={
                "nodes": ["u0", "u1", "u2", "inter"],
                "edges": [["u0", "inter"], ["inter", "u1"], ["inter", "u2"]],
            },
        )
        val, sentinel = compute_f6(prop, nx.DiGraph())
        assert val < F6_SENTINEL
        assert not sentinel

    def test_temporal_completeness_false_returns_nan(self) -> None:
        """temporal_completeness=False must return NaN."""
        import math

        prop = _make_prop(temporal_completeness=False)
        val, _ = compute_f6(prop, nx.DiGraph())
        assert math.isnan(val)


class TestExtractFeatures:
    """Integration tests for extract_features."""

    def test_returns_all_six_features(self) -> None:
        """extract_features must return all six feature names."""
        prop = _make_prop(
            subreddit="science",
            is_default=False,
            title="research experiment data",
        )
        vals, sentinels = extract_features(prop, nx.DiGraph())
        expected_names = [
            "account_age_days",
            "account_karma",
            "subreddit_coherence",
            "time_to_first_crosspost_s",
            "first_hour_comment_velocity",
            "network_distance_mean",
        ]
        for name in expected_names:
            assert name in vals, f"Missing feature: {name}"

    def test_sentinel_flags_correct(self) -> None:
        """Sentinel flags must be set for F3, F4, F6 default cases."""
        prop = _make_prop(
            subreddit="AskReddit",  # default — F3 sentinel
            is_default=True,
            crossposts=[],  # no crosspost — F4 sentinel
            comments=[],  # < 3 engagers — F6 sentinel
        )
        vals, sentinels = extract_features(prop, nx.DiGraph())
        assert vals["subreddit_coherence"] == F3_SENTINEL
        assert vals["time_to_first_crosspost_s"] == F4_SENTINEL
        assert vals["network_distance_mean"] == F6_SENTINEL
        assert sentinels.get("subreddit_coherence") is True
        assert sentinels.get("time_to_first_crosspost_s") is True
        assert sentinels.get("network_distance_mean") is True


class TestRunFeaturesAuditFields:
    """End-to-end tests: run_features writes feature_values etc. to audit.jsonl."""

    def _write_propagation_json(self, case_dir: Path, prop: dict[str, Any]) -> None:
        """Write propagation.json into case_dir/input/."""
        input_dir = case_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "artefacts").mkdir(exist_ok=True)
        with open(input_dir / "propagation.json", "w", encoding="utf-8") as fh:
            json.dump(prop, fh)

    def test_features_complete_contains_feature_values(self, tmp_path: Path) -> None:
        """features.complete audit entry must include feature_values dict."""
        prop = _make_prop(
            subreddit="science",
            is_default=False,
            title="research experiment data findings",
            desc="science research study data experiment",
            top50=["research experiment study data findings"] * 20,
        )
        self._write_propagation_json(tmp_path, prop)
        audit_path = tmp_path / "audit.jsonl"

        run_features(tmp_path, "CASE-TEST", audit_path, seed=42)

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "features.complete")

        assert len(complete["outputs"]) == 1
        out = complete["outputs"][0]
        assert "feature_values" in out, "feature_values missing from features.complete"
        fv = out["feature_values"]
        for name in [
            "account_age_days",
            "account_karma",
            "subreddit_coherence",
            "time_to_first_crosspost_s",
            "first_hour_comment_velocity",
        ]:
            assert name in fv, f"feature_values missing key: {name}"

    def test_features_complete_contains_sentinel_triggered(
        self, tmp_path: Path
    ) -> None:
        """features.complete audit entry must include sentinel_triggered dict."""
        prop = _make_prop(
            subreddit="AskReddit",
            is_default=True,
            crossposts=[],
        )
        self._write_propagation_json(tmp_path, prop)
        audit_path = tmp_path / "audit.jsonl"

        run_features(tmp_path, "CASE-TEST", audit_path, seed=42)

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "features.complete")
        out = complete["outputs"][0]

        assert "sentinel_triggered" in out
        st = out["sentinel_triggered"]
        assert st.get("subreddit_coherence") is True
        assert st.get("time_to_first_crosspost_s") is True

    def test_features_complete_contains_temporal_completeness(
        self, tmp_path: Path
    ) -> None:
        """features.complete audit entry must include temporal_completeness bool."""
        prop = _make_prop(temporal_completeness=True)
        self._write_propagation_json(tmp_path, prop)
        audit_path = tmp_path / "audit.jsonl"

        run_features(tmp_path, "CASE-TEST", audit_path, seed=42)

        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "features.complete")
        out = complete["outputs"][0]

        assert "temporal_completeness" in out
        assert isinstance(out["temporal_completeness"], bool)

    def test_sentinel_values_are_json_serialisable(self, tmp_path: Path) -> None:
        """sentinel_triggered values must be plain Python bools, not numpy bools."""
        prop = _make_prop(
            subreddit="AskReddit",
            is_default=True,
        )
        self._write_propagation_json(tmp_path, prop)
        audit_path = tmp_path / "audit.jsonl"

        run_features(tmp_path, "CASE-TEST", audit_path, seed=42)

        # If numpy bools leaked, json.loads would still succeed but isinstance
        # check against bool would fail (numpy.bool_ is not bool).
        lines = audit_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        complete = next(e for e in entries if e["event"] == "features.complete")
        st = complete["outputs"][0].get("sentinel_triggered", {})
        for key, val in st.items():
            msg = f"sentinel_triggered[{key}] is not bool: {type(val)}"
            assert type(val) is bool, msg  # noqa: E721
