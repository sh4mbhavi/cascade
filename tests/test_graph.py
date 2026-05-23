"""Tests for cascade.graph — Stage 2 propagation graph construction.

Covers:
- Minimal graph: post node + account node + authored edge
- Crossposts and comments contribute correct node/edge counts
- GraphML serialisation: file exists, non-empty, reloadable with correct counts
- Audit log: graph.begin and graph.complete events with graphml sha256
- Error path: missing propagation.json raises FileNotFoundError
- Fallback: propagation.json at case root (simulated-data layout) still works
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from cascade.graph import run_graph

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_propagation(
    directory: Path,
    *,
    post_id: str = "t3_abc123",
    author: str = "redditor_x",
    subreddit: str = "news",
    created_utc: str = "2026-04-01T12:00:00Z",
    account_created_utc: str = "2024-01-15T08:00:00Z",
    karma_at_post: int = 1200,
    crossposts: list[dict] | None = None,  # type: ignore[type-arg]
    comments: list[dict] | None = None,  # type: ignore[type-arg]
) -> Path:
    """Write a propagation.json to *directory* and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "post_id": post_id,
        "author": author,
        "subreddit": subreddit,
        "created_utc": created_utc,
        "account": {
            "created_utc": account_created_utc,
            "karma_at_post": karma_at_post,
        },
        "crossposts": crossposts or [],
        "comments": comments or [],
    }
    prop_path = directory / "propagation.json"
    prop_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return prop_path


def _crosspost(idx: int) -> dict:  # type: ignore[type-arg]
    return {
        "id": f"xp_{idx}",
        "created_utc": f"2026-04-01T1{idx}:00:00Z",
        "author": f"xp_author_{idx}",
        "subreddit": f"sub_{idx}",
        "is_bot": False,
    }


def _comment(idx: int) -> dict:  # type: ignore[type-arg]
    return {
        "id": f"c_{idx}",
        "created_utc": f"2026-04-01T13:0{idx}:00Z",
        "author": f"commenter_{idx}",
        "status": "active",
    }


def _read_audit(audit_path: Path) -> list[dict]:  # type: ignore[type-arg]
    return [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run(case_dir: Path, case_id: str = "CASE-GRAPH-001", seed: int = 0) -> object:
    audit_path = case_dir / "audit.jsonl"
    return run_graph(case_dir, case_id, audit_path, seed)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGraphNodeEdgeCounts:
    """Node and edge count correctness for various propagation shapes."""

    def test_graph_builds_post_account_nodes(self, tmp_path: Path) -> None:
        """Minimal propagation (no crossposts, no comments) → 2 nodes, 1 edge."""
        input_dir = tmp_path / "input"
        _write_propagation(input_dir)

        result = _run(tmp_path)
        g: nx.DiGraph = result["graph"]  # type: ignore[index]

        # post node + account node
        assert g.number_of_nodes() == 2
        # authored edge
        assert g.number_of_edges() == 1

        # verify node types
        node_types = {data.get("node_type") for _, data in g.nodes(data=True)}
        assert "post" in node_types
        assert "account" in node_types

        # verify edge type
        edge_types = {data.get("edge_type") for _, _, data in g.edges(data=True)}
        assert "authored" in edge_types

    def test_graph_counts_crossposts_and_comments(self, tmp_path: Path) -> None:
        """2 crossposts + 3 comments → 7 nodes, 6 edges."""
        input_dir = tmp_path / "input"
        _write_propagation(
            input_dir,
            crossposts=[_crosspost(0), _crosspost(1)],
            comments=[_comment(0), _comment(1), _comment(2)],
        )

        result = _run(tmp_path)
        g: nx.DiGraph = result["graph"]  # type: ignore[index]

        # 1 post + 1 account + 2 crosspost + 3 comment = 7
        assert g.number_of_nodes() == 7
        # 1 authored + 2 crossposted_to + 3 comments_on = 6
        assert g.number_of_edges() == 6

    def test_graph_node_types_are_correct(self, tmp_path: Path) -> None:
        """Every node must carry a node_type attribute matching its kind."""
        input_dir = tmp_path / "input"
        _write_propagation(
            input_dir,
            crossposts=[_crosspost(0)],
            comments=[_comment(0)],
        )

        result = _run(tmp_path)
        g: nx.DiGraph = result["graph"]  # type: ignore[index]

        node_types = [data["node_type"] for _, data in g.nodes(data=True)]
        assert node_types.count("post") == 1
        assert node_types.count("account") == 1
        assert node_types.count("crosspost") == 1
        assert node_types.count("comment") == 1

    def test_graph_edge_types_are_correct(self, tmp_path: Path) -> None:
        """Every edge must carry an edge_type attribute."""
        input_dir = tmp_path / "input"
        _write_propagation(
            input_dir,
            crossposts=[_crosspost(0)],
            comments=[_comment(0)],
        )

        result = _run(tmp_path)
        g: nx.DiGraph = result["graph"]  # type: ignore[index]

        edge_types = [data.get("edge_type") for _, _, data in g.edges(data=True)]
        assert "authored" in edge_types
        assert "crossposted_to" in edge_types
        assert "comments_on" in edge_types


class TestGraphMLSerialisation:
    """GraphML artefact correctness."""

    def test_graph_serialises_to_graphml(self, tmp_path: Path) -> None:
        """graph.graphml must exist and be non-empty after run_graph."""
        input_dir = tmp_path / "input"
        _write_propagation(
            input_dir, crossposts=[_crosspost(0)], comments=[_comment(0)]
        )

        _run(tmp_path)

        graphml_path = tmp_path / "artefacts" / "graph.graphml"
        assert graphml_path.exists()
        assert graphml_path.stat().st_size > 0

    def test_graphml_reloads_with_correct_counts(self, tmp_path: Path) -> None:
        """Reloading graph.graphml must reproduce the same node/edge counts."""
        input_dir = tmp_path / "input"
        _write_propagation(
            input_dir,
            crossposts=[_crosspost(0), _crosspost(1)],
            comments=[_comment(0), _comment(1), _comment(2)],
        )

        result = _run(tmp_path)
        g_original: nx.DiGraph = result["graph"]  # type: ignore[index]

        graphml_path = tmp_path / "artefacts" / "graph.graphml"
        g_reloaded: nx.DiGraph = nx.read_graphml(str(graphml_path))

        assert g_reloaded.number_of_nodes() == g_original.number_of_nodes()
        assert g_reloaded.number_of_edges() == g_original.number_of_edges()

    def test_graphml_path_in_result(self, tmp_path: Path) -> None:
        """result['graphml_path'] must be a relative path ending in .graphml."""
        input_dir = tmp_path / "input"
        _write_propagation(input_dir)

        result = _run(tmp_path)

        assert result["graphml_path"].endswith(".graphml")  # type: ignore[index]
        # must be relative (no leading slash)
        assert not result["graphml_path"].startswith("/")  # type: ignore[index]


class TestGraphAuditLog:
    """Audit log correctness for Stage 2."""

    def test_graph_writes_audit_entries(self, tmp_path: Path) -> None:
        """run_graph must write exactly one graph.begin and one graph.complete entry."""
        input_dir = tmp_path / "input"
        _write_propagation(input_dir)

        audit_path = tmp_path / "audit.jsonl"
        run_graph(tmp_path, "CASE-GRAPH-AUDIT", audit_path, seed=99)

        entries = _read_audit(audit_path)
        events = [e["event"] for e in entries]

        assert events.count("graph.begin") == 1
        assert events.count("graph.complete") == 1

    def test_graph_complete_has_graphml_sha256(self, tmp_path: Path) -> None:
        """graph.complete output must contain a 64-char sha256 of graph.graphml."""
        input_dir = tmp_path / "input"
        _write_propagation(input_dir)

        audit_path = tmp_path / "audit.jsonl"
        run_graph(tmp_path, "CASE-GRAPH-HASH", audit_path, seed=0)

        entries = _read_audit(audit_path)
        complete = next(e for e in entries if e["event"] == "graph.complete")

        assert len(complete["outputs"]) >= 1
        output = complete["outputs"][0]
        assert "sha256" in output
        assert len(output["sha256"]) == 64
        assert all(c in "0123456789abcdef" for c in output["sha256"])

    def test_graph_audit_entries_have_utc_timestamps(self, tmp_path: Path) -> None:
        """Every audit entry from run_graph must end with Z."""
        input_dir = tmp_path / "input"
        _write_propagation(input_dir)

        audit_path = tmp_path / "audit.jsonl"
        run_graph(tmp_path, "CASE-GRAPH-TS", audit_path, seed=0)

        for entry in _read_audit(audit_path):
            assert entry["ts"].endswith("Z")


class TestGraphErrorPaths:
    """Error handling for Stage 2."""

    def test_graph_missing_propagation_raises_filenotfound(
        self, tmp_path: Path
    ) -> None:
        """Empty case_dir (no propagation.json anywhere) must raise FileNotFoundError."""  # noqa: E501
        audit_path = tmp_path / "audit.jsonl"

        with pytest.raises(FileNotFoundError):
            run_graph(tmp_path, "CASE-MISSING", audit_path, seed=0)

    def test_graph_falls_back_to_root_propagation(self, tmp_path: Path) -> None:
        """propagation.json at case root (simulated-data layout) must still work."""
        # Write propagation.json at the case root, NOT inside input/
        _write_propagation(tmp_path)

        audit_path = tmp_path / "audit.jsonl"
        result = run_graph(tmp_path, "CASE-ROOT-PROP", audit_path, seed=0)

        g: nx.DiGraph = result["graph"]  # type: ignore[index]
        # at minimum: 1 post node + 1 account node
        assert g.number_of_nodes() >= 2
        assert g.number_of_edges() >= 1
