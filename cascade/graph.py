"""Stage 2: Build a directed propagation graph from metadata.

Reads ``input/propagation.json`` (or ``propagation.json`` for simulated data)
and constructs a directed graph with post, account, crosspost, and comment
nodes. Serialises to GraphML for chain-of-custody purposes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

import networkx as nx
from rich.console import Console

from cascade import audit as audit_mod
from cascade.config import TERMINAL_WIDTH
from cascade.manifest import sha256_file

console = Console()


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


class GraphResult(TypedDict):
    """Output of Stage 2."""

    graph: nx.DiGraph
    graphml_path: str


def _load_propagation(
    case_dir: Path, input_dir: Path | None = None
) -> tuple[dict[str, Any], str]:
    """Load propagation.json from the case directory.

    Checks ``input_dir/propagation.json`` first, then ``propagation.json``
    at the case root (used by simulated data).

    Args:
        case_dir: Path to case directory.
        input_dir: Override search directory. Defaults to ``case_dir / "input"``.

    Returns:
        Tuple of (parsed propagation dict, resolved path string).

    Raises:
        FileNotFoundError: If propagation.json is not found in either location.
    """
    resolved_input = input_dir if input_dir is not None else case_dir / "input"
    prop_path = resolved_input / "propagation.json"
    if not prop_path.exists():
        prop_path = case_dir / "propagation.json"
    if not prop_path.exists():
        raise FileNotFoundError(
            f"Propagation metadata not found in {resolved_input} or {case_dir}"
        )
    with open(prop_path, encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data, prop_path.name


def _build_graph(prop_data: dict[str, Any]) -> nx.DiGraph:
    """Construct a directed graph from parsed propagation data.

    Nodes:
        - post node (node_type="post")
        - account node (node_type="account", linked via "authored" edge)
        - crosspost nodes (node_type="crosspost")
        - comment nodes (node_type="comment")

    Args:
        prop_data: Parsed propagation.json dict.

    Returns:
        Directed NetworkX graph.
    """
    g: nx.DiGraph = nx.DiGraph()

    post_id = str(prop_data.get("post_id", "unknown"))

    # Post node
    g.add_node(
        post_id,
        node_type="post",
        created_utc=str(prop_data.get("created_utc", "")),
        author=str(prop_data.get("author", "")),
        subreddit=str(prop_data.get("subreddit", "")),
    )

    # Account node
    account = prop_data.get("account", {})
    account_node = f"account_{prop_data.get('author', 'unknown')}"
    g.add_node(
        account_node,
        node_type="account",
        created_utc=str(account.get("created_utc", "")),
        karma_at_post=str(account.get("karma_at_post", 0)),
    )
    g.add_edge(account_node, post_id, edge_type="authored")

    # Crosspost nodes
    for xp in prop_data.get("crossposts", []):
        xp_id = str(xp["id"])
        g.add_node(
            xp_id,
            node_type="crosspost",
            created_utc=str(xp.get("created_utc", "")),
            author=str(xp.get("author", "")),
            subreddit=str(xp.get("subreddit", "")),
            is_bot=str(xp.get("is_bot", False)),
        )
        g.add_edge(post_id, xp_id, edge_type="crossposted_to")

    # Comment nodes
    for comment in prop_data.get("comments", []):
        c_id = str(comment["id"])
        g.add_node(
            c_id,
            node_type="comment",
            created_utc=str(comment.get("created_utc", "")),
            author=str(comment.get("author", "")),
            status=str(comment.get("status", "active")),
        )
        g.add_edge(c_id, post_id, edge_type="comments_on")

    return g


def run_graph(
    case_dir: Path,
    case_id: str,
    audit_path: Path,
    seed: int,
    input_dir: Path | None = None,
) -> GraphResult:
    """Run Stage 2: build propagation graph from propagation.json.

    Reads ``input/propagation.json`` (or ``propagation.json`` for simulated
    data) and constructs a directed graph with post, account, crosspost, and
    comment nodes. Serialises to GraphML.

    Args:
        case_dir: Path to case directory.
        case_id: Case identifier string.
        audit_path: Path to ``audit.jsonl``.
        seed: Random seed for this run.
        input_dir: Override directory for ``propagation.json``. Defaults to
            ``case_dir / "input"``.

    Returns:
        :class:`GraphResult` with the graph and path to the GraphML artefact.

    Raises:
        FileNotFoundError: If propagation.json is missing.
    """
    t0 = time.monotonic()
    console.print(_rule("─── STAGE 2: Build the graph "))

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="graph",
            event="graph.begin",
            operation="begin graph construction",
            inputs=[],
            outputs=[],
            seed=seed,
        ),
    )

    prop_data, prop_filename = _load_propagation(case_dir, input_dir=input_dir)

    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Reading propagation:  [dim]{prop_filename}[/dim]"
    )

    g = _build_graph(prop_data)

    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Building graph:       "
        f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges"
    )

    artefacts_dir = case_dir / "artefacts"
    artefacts_dir.mkdir(exist_ok=True)
    graphml_path = artefacts_dir / "graph.graphml"
    nx.write_graphml(g, str(graphml_path))

    rel_graphml = graphml_path.relative_to(case_dir).as_posix()
    graph_hash = sha256_file(graphml_path)

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="graph",
            event="graph.complete",
            operation="graph serialised to graphml",
            inputs=["input/propagation.json"],
            outputs=[{"path": rel_graphml, "sha256": graph_hash}],
            seed=seed,
        ),
    )

    console.print(
        f"[green][+][/green] Graph serialised:     [dim]{graphml_path.name}[/dim]"
    )
    console.print("[green][+][/green] Audit entry written:  graph.complete")
    elapsed = time.monotonic() - t0
    console.print(_rule(f"─── STAGE 2 complete ({elapsed:.2f}s) "))
    console.print()

    return GraphResult(graph=g, graphml_path=rel_graphml)
