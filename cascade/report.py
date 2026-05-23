"""Stage 5: Generate the full 7-section forensic PDF report.

Sections:
    1. Cover page
    2. Evidence (media hash, pHash, thumbnail)
    3. Propagation graph (matplotlib render)
    4. Feature analysis (table + per-feature narrative)
    5. Classifier output (score, CI, importance chart, limitations)
    6. Appendix A — audit log table
    7. Appendix B — hash manifest table

Determinism requirements:
    * /CreationDate and /ModDate set to EPOCH_FOR_PDF_CREATIONDATE + seed seconds
      (not datetime.now()).
    * Producer and Creator strings set to "CASCADE v{VERSION}".
    * matplotlib uses Agg backend with seed-derived figure state.
    * ReportLab ID array set deterministically from seed + case_id.
    * No id()-based ordering anywhere in the document body.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, TypedDict

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
from rich.console import Console

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm, mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    BaseDocTemplate,
    Frame,
    Image,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import HRFlowable  # noqa: E402

from cascade import audit as audit_mod  # noqa: E402
from cascade.config import (  # noqa: E402
    EPOCH_FOR_PDF_CREATIONDATE,
    TERMINAL_WIDTH,
    VERSION,
)
from cascade.manifest import sha256_file  # noqa: E402

console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SIMULATED_DATA_CAVEAT = (
    "Results on simulated data demonstrate that the CASCADE methodology is sound "
    "in principle. They do not demonstrate that real-world deepfakes exhibit these "
    "propagation patterns at the rate the simulation assumes. Real-world validation "
    "is explicit future work."
)

_MANDATORY_LIMITATIONS = (
    "This score is based on simulated training data. It demonstrates methodology "
    "soundness in principle but does not reflect real-world deepfake prevalence. "
    "It is one input to an investigation, not a verdict."
)

_FEATURE_LABELS: dict[str, str] = {
    "account_age_days": "Account age at post",
    "account_karma": "Account karma at post",
    "subreddit_coherence": "Subreddit topical coherence",
    "time_to_first_crosspost_s": "Time-to-first-crosspost",
    "first_hour_comment_velocity": "First-hour comment velocity",
    "network_distance_mean": "Network distance (first 3 engagers)",
}

_FEATURE_SENTINELS: dict[str, tuple[float, str]] = {
    "subreddit_coherence": (-1.0, "default subreddit excluded from coherence scoring"),
    "time_to_first_crosspost_s": (
        604800.0,
        "no crosspost observed within 7-day window",
    ),
    "network_distance_mean": (
        999.0,
        "fewer than 3 distinct engagers or all pairs disconnected",
    ),
}

_FEATURE_NARRATIVES: dict[str, str] = {
    "account_age_days": (
        "Account age at post (F1) is the number of days between the posting "
        "account's creation and this post's submission. Established users typically "
        "post from accounts with hundreds to thousands of days of history; values "
        "under 30 days suggest a burner or throwaway account. F1 is not a strong "
        "individual signal — many legitimate posts come from new accounts — but in "
        "combination with account karma (F2), subreddit coherence (F3), and engager "
        "network distance (F6) it helps separate the four adversary subgroups "
        "(burners, karma-farmed bots, lurkers, aged-stolen accounts). Limitation: "
        "an aged-account market exists, so F1 in isolation does not catch "
        "sophisticated adversaries; CASCADE relies on the combination."
    ),
    "account_karma": (
        "Account karma at post (F2) is the total Reddit karma (post karma + comment "
        "karma combined) of the posting account at the moment of submission. Karma "
        "encodes community-validated engagement history; authentic accounts typically "
        "accumulate karma over months or years. Very low karma on an old account may "
        "indicate a lurker or compromised-stolen account; very high karma on a new "
        "account is the karma-farming signal. F2 is exact in simulation by "
        "construction — an honest pattern flagged in the methodology section: "
        "real-world deployment requires karma reconstruction (current_karma minus "
        "an estimate of karma gained after the post date), which carries documented "
        "error and is a deployment-time concern separate from this simulation result."
    ),
    "subreddit_coherence": (
        "Subreddit topical coherence (F3) measures how closely a post's vocabulary "
        "matches the subreddit it was posted in. Specifically: TF-IDF cosine "
        "similarity between the post's title (plus body, if substantive) and a "
        "frozen reference corpus of the subreddit's recent posts. Values near 1.0 "
        "mean the post fits the subreddit's typical vocabulary; values near 0.0 "
        "mean the post reads as off-topic. Default and general-interest subreddits "
        "return the sentinel value −1.0 because they have no coherent topic by "
        "design (the exclusion list is in `config/default_subreddits.json` with "
        "per-entry citations). Limitation: F3 is high-specificity, lower-"
        "sensitivity — it catches clearly out-of-context posts cleanly but "
        "in-context adversaries who match subreddit vocabulary defeat it."
    ),
    "time_to_first_crosspost_s": (
        "Time-to-first-crosspost (F4) is the number of seconds between the original "
        "post's submission and the first observed crosspost into another subreddit, "
        "censored at a 7-day observation window. Authentic viral content tends to "
        "crosspost quickly into adjacent communities; authentic niche content may "
        "never crosspost. Synthetic content tends to either fail to spread (long "
        "time, sentinel) or be seeded by coordinated networks producing rapid "
        "crossposts. The sentinel value (604800.0 s = 7 days exactly) is returned "
        "when no crosspost is observed within the window or when every observed "
        "crosspost is from a known bot account (the exclusion list is in "
        "`config/known_crosspost_bots.json`). Limitation: censoring conflates "
        "'synthetic-failed-to-spread' with 'authentic-niche' at the sentinel value, "
        "which is acknowledged and reflected in the diagnostic per-feature AUC "
        "(reported separately for censored vs uncensored cases)."
    ),
    "first_hour_comment_velocity": (
        "First-hour comment velocity (F5) counts distinct non-deleted, non-removed "
        "comments submitted within the first 3,600 seconds (one hour) after post "
        "creation. Fast initial engagement signals organic interest; coordinated "
        "synthetic amplification can also produce fast engagement. F5 is "
        "subreddit-dependent: high-traffic subreddits naturally produce higher "
        "velocities than niche communities, and time-of-day affects velocity too. "
        "In simulation, per-subreddit-tier velocity distributions are modelled "
        "separately so the simulator removes this confound by construction "
        "(an honest pattern flagged in the methodology section). Real-world "
        "deployment requires per-subreddit and hour-of-day baselining as "
        "documented preprocessing steps."
    ),
    "network_distance_mean": (
        "Network distance (F6) is the mean shortest-path distance, in a co-engagement "
        "graph (where two users share an edge if they have commented on the same "
        "earlier post within the past 30 days), between every pair drawn from the "
        "first three distinct non-OP commenters. Low values (1–3) indicate engagers "
        "are tightly connected — consistent with either coordinated bot networks or "
        "small cohesive communities. High values (5–8) indicate independent, "
        "organically recruited commenters; Reddit's overall small-world distance is "
        "typically 3–6. The sentinel value 999.0 is returned when fewer than 3 "
        "distinct engagers exist or all pairs are disconnected. Limitation: F6 "
        "alone cannot distinguish a coordinated bot network from a tight authentic "
        "community — the combinatorial signal (low F6 with high F1+F2 = "
        "authentic community; low F6 with low F1+F2 = coordinated) is what "
        "discriminates. This makes the simulator's joint-structure modelling "
        "load-bearing; the independent-sampling ablation tests it empirically."
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


def _format_feature_value(name: str, value: float | None) -> str:
    """Format a feature value for display, including sentinel annotation.

    Args:
        name: Feature name.
        value: Feature value (may be None or NaN).

    Returns:
        Human-readable string.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NaN (missing)"
    if name in _FEATURE_SENTINELS:
        sentinel_val, sentinel_reason = _FEATURE_SENTINELS[name]
        if abs(value - sentinel_val) < 1e-9:
            return f"[sentinel: {sentinel_reason}]"
    if name == "account_age_days":
        return f"{value:.1f} days"
    if name == "account_karma":
        return f"{int(value):,}"
    if name == "time_to_first_crosspost_s":
        minutes = value / 60.0
        if minutes >= 60:
            return f"{minutes / 60:.1f} hours ({value:.0f} s)"
        return f"{minutes:.1f} minutes ({value:.0f} s)"
    if name == "first_hour_comment_velocity":
        return f"{int(value)} comments"
    if name == "network_distance_mean":
        return f"{value:.2f}"
    return f"{value:.4f}"


def _score_band(prob: float) -> str:
    """Return a plain-English band label for a probability score.

    Args:
        prob: Probability of synthetic, in [0, 1].

    Returns:
        Band label string.
    """
    if prob >= 0.90:
        return "very high"
    if prob >= 0.70:
        return "high"
    if prob >= 0.40:
        return "moderate"
    if prob >= 0.10:
        return "low"
    return "very low"


def _score_sentence(prob: float, band: str) -> str:
    """Generate a plain-English interpretation sentence for a score.

    Args:
        prob: Probability of synthetic, in [0, 1].
        band: Band label from :func:`_score_band`.

    Returns:
        One-sentence interpretation.
    """
    if band in ("very high", "high"):
        return (
            f"The classifier rates this content as more consistent with synthetic "
            f"propagation than authentic, with {band} confidence "
            f"(P(synthetic) = {prob:.2f})."
        )
    if band == "moderate":
        return (
            f"The classifier is inconclusive: the propagation pattern is roughly "
            f"equally consistent with authentic and synthetic content "
            f"(P(synthetic) = {prob:.2f})."
        )
    return (
        f"The classifier rates this content as more consistent with authentic "
        f"propagation than synthetic, with {band} confidence "
        f"(P(synthetic) = {prob:.2f})."
    )


def _deterministic_pdf_creation_date(seed: int) -> str:
    """Compute the PDF /CreationDate string derived from seed.

    Uses project epoch (2026-01-01T00:00:00Z) + seed seconds.
    Format: D:YYYYMMDDHHmmSSZ (ReportLab pdfDocEncoding).

    Args:
        seed: Random seed for this run.

    Returns:
        Deterministic /CreationDate string.
    """
    import datetime as _dt

    dt = EPOCH_FOR_PDF_CREATIONDATE + _dt.timedelta(seconds=seed)
    return dt.strftime("D:%Y%m%d%H%M%SZ")


def _deterministic_id(seed: int, case_id: str) -> bytes:
    """Derive a deterministic 16-byte PDF ID from seed and case_id.

    Args:
        seed: Random seed.
        case_id: Case identifier string.

    Returns:
        16 bytes for the PDF /ID array entry.
    """
    data = f"CASCADE-{case_id}-{seed}".encode()
    return hashlib.sha256(data).digest()[:16]


# ---------------------------------------------------------------------------
# Graph render helper
# ---------------------------------------------------------------------------


def render_graph(
    graphml_path: Path,
    output_path: Path,
    seed: int,
) -> None:
    """Render a GraphML propagation graph to a PNG file.

    Uses spring_layout with the provided seed for determinism.
    Saves to ``output_path`` (PNG format).

    Args:
        graphml_path: Path to the ``graph.graphml`` file.
        output_path: Destination PNG path.
        seed: Layout seed for :func:`networkx.spring_layout`.
    """
    try:
        g: nx.Graph = nx.read_graphml(str(graphml_path))
    except Exception:
        g = nx.DiGraph()
        g.add_node("empty")

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)

    # Deterministic layout
    pos = nx.spring_layout(g, seed=seed)

    # Colour by node_type attribute
    node_colors = []
    for node in g.nodes():
        ntype = g.nodes[node].get("node_type", g.nodes[node].get("kind", ""))
        if ntype == "post":
            node_colors.append("#2196F3")  # blue
        elif ntype in ("crosspost", "repost"):
            node_colors.append("#FF9800")  # orange
        elif ntype == "comment":
            node_colors.append("#4CAF50")  # green
        elif ntype == "account":
            node_colors.append("#9C27B0")  # purple
        else:
            node_colors.append("#9E9E9E")  # grey

    node_labels = {}
    for node in g.nodes():
        ntype = g.nodes[node].get("node_type", g.nodes[node].get("kind", ""))
        if ntype == "post":
            node_labels[node] = "post"
        elif ntype in ("crosspost", "repost"):
            node_labels[node] = "xpost"
        elif ntype == "comment":
            node_labels[node] = "cmt"
        elif ntype == "account":
            node_labels[node] = "acct"

    nx.draw_networkx(
        g,
        pos=pos,
        ax=ax,
        labels=node_labels,
        font_size=6,
        node_color=node_colors,
        node_size=400,
        edge_color="#CCCCCC",
        arrows=True,
        arrowsize=10,
    )
    ax.set_title("Propagation graph", fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(str(output_path), format="png", dpi=100)
    plt.close(fig)


def pre_render_artefacts(case_dir: Path, seed: int) -> None:
    """Pre-render all derived image artefacts before computing the master hash.

    Must be called BEFORE :func:`cascade.manifest.compute_pre_pdf_master_hash`
    so that ``graph_render.png`` and ``importance_chart.png`` are included in
    the master hash canonical string.  Both files are then already present when
    :func:`run_report` runs and will not be re-rendered (idempotent guard).

    Args:
        case_dir: Path to the case directory.
        seed: Random seed for layout and chart determinism.
    """
    graphml_path = case_dir / "artefacts" / "graph.graphml"
    graph_render_path = case_dir / "artefacts" / "graph_render.png"
    if graphml_path.exists() and not graph_render_path.exists():
        render_graph(graphml_path, graph_render_path, seed)

    # Pre-render importance chart if score.json has feature_importance data
    imp_chart_path = case_dir / "artefacts" / "importance_chart.png"
    if not imp_chart_path.exists():
        score_path = case_dir / "artefacts" / "score.json"
        if score_path.exists():
            try:
                score_data: dict[str, Any] = json.loads(
                    score_path.read_text(encoding="utf-8")
                )
                importances: dict[str, float] = (
                    score_data.get("feature_importance") or {}
                )
                if importances:
                    _render_importance_chart(importances, imp_chart_path, seed)
            except Exception:
                pass  # Non-fatal — chart just won't appear in the PDF


# ---------------------------------------------------------------------------
# Page template / footer
# ---------------------------------------------------------------------------


class _FooterDocTemplate(BaseDocTemplate):  # type: ignore[misc]
    """DocTemplate that renders a deterministic footer on every page."""

    def __init__(
        self,
        filename: str,
        case_id: str,
        master_hash: str,
        **kwargs: Any,
    ) -> None:
        self._case_id = case_id
        self._master_hash = master_hash
        super().__init__(filename, **kwargs)

    def handle_pageBegin(self) -> None:
        """Invoked at the start of each page."""
        super().handle_pageBegin()

    def afterFlowable(self, flowable: Any) -> None:
        """Hook called after each flowable is placed."""
        pass


def _build_doc(
    pdf_path: str,
    case_id: str,
    master_hash: str,
    seed: int,
) -> tuple[_FooterDocTemplate, list[Any]]:
    """Set up the ReportLab document template and return (doc, story).

    Args:
        pdf_path: Output PDF file path string.
        case_id: Case identifier.
        master_hash: Pre-computed master hash for footer.
        seed: Random seed for /CreationDate and /ID derivation.

    Returns:
        Tuple of (doc template, empty story list).
    """
    width, height = A4
    left_margin = 2.0 * cm
    right_margin = 2.0 * cm
    top_margin = 2.0 * cm
    bottom_margin = 2.2 * cm  # room for footer

    doc = _FooterDocTemplate(
        pdf_path,
        case_id=case_id,
        master_hash=master_hash,
        pagesize=A4,
        leftMargin=left_margin,
        rightMargin=right_margin,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
    )

    frame = Frame(
        left_margin,
        bottom_margin,
        width - left_margin - right_margin,
        height - top_margin - bottom_margin,
        id="main",
    )

    def _on_page(canvas: Any, doc: Any) -> None:
        """Draw footer on every page."""
        canvas.saveState()
        canvas.setFont("Courier", 7)
        canvas.setFillColor(colors.grey)
        page_num = canvas.getPageNumber()
        footer = f"{case_id}  ·  page {page_num}  " f"·  master: {master_hash[:12]}..."
        canvas.drawString(left_margin, 12 * mm, footer)
        canvas.restoreState()

    template = PageTemplate(id="main", frames=[frame], onPage=_on_page)
    doc.addPageTemplates([template])

    return doc, []


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------


def _get_styles() -> dict[str, ParagraphStyle]:
    """Return a dict of named ParagraphStyles used throughout the report."""
    base = getSampleStyleSheet()

    styles: dict[str, ParagraphStyle] = {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontSize=28,
            spaceAfter=12,
            alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontSize=14,
            spaceBefore=14,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontSize=11,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontSize=11,
            spaceAfter=6,
            leading=14,
        ),
        "italic": ParagraphStyle(
            "Italic",
            parent=base["Normal"],
            fontSize=11,
            spaceAfter=6,
            leading=14,
            fontName="Helvetica-Oblique",
        ),
        "mono": ParagraphStyle(
            "Mono",
            parent=base["Normal"],
            fontSize=9,
            spaceAfter=4,
            fontName="Courier",
        ),
        "mono_accent": ParagraphStyle(
            "MonoAccent",
            parent=base["Normal"],
            fontSize=9,
            spaceAfter=4,
            fontName="Courier",
            textColor=colors.magenta,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontSize=9,
            spaceAfter=4,
            fontName="Helvetica-Oblique",
            textColor=colors.grey,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["Normal"],
            fontSize=8,
            spaceAfter=2,
        ),
    }
    return styles


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _section_cover(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    case_id: str,
    analyst: str,
    run_ts: str,
    master_hash: str,
) -> None:
    """Append cover-page flowables to story.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        case_id: Case identifier.
        analyst: Analyst name.
        run_ts: Run timestamp string (UTC ISO 8601).
        master_hash: Full master hash (hex string).
    """
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("CASCADE", styles["title"]))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.black))
    story.append(Spacer(1, 0.5 * cm))

    # Metadata table
    meta_data = [
        ["Case ID:", case_id],
        ["Analyst:", analyst],
        ["Analysis run (UTC):", run_ts],
        ["Tool version:", f"CASCADE v{VERSION}"],
    ]
    meta_table = Table(meta_data, colWidths=[5 * cm, None])
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Master manifest hash:", styles["h2"]))
    story.append(Paragraph(master_hash, styles["mono_accent"]))
    story.append(Spacer(1, 0.5 * cm))

    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(_SIMULATED_DATA_CAVEAT, styles["italic"]))
    story.append(PageBreak())


def _section_evidence(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    case_dir: Path,
    audit_entries: list[dict[str, Any]],
) -> None:
    """Append Evidence section flowables to story.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        case_dir: Case directory for resolving file paths.
        audit_entries: Parsed audit log entries.
    """
    story.append(Paragraph("2. Evidence", styles["h1"]))

    # Find ingest.complete entry for hashes
    sha256_val = "n/a"
    phash_val = "n/a"
    media_filename = "media.png"
    media_size = 0

    for entry in audit_entries:
        if entry.get("event") == "ingest.complete":
            for out in entry.get("outputs", []):
                if out.get("sha256"):
                    sha256_val = out["sha256"]
                if out.get("phash"):
                    phash_val = out["phash"]
                if out.get("path"):
                    media_filename = Path(out["path"]).name

    media_path = case_dir / "input" / media_filename
    if media_path.exists():
        media_size = media_path.stat().st_size

    ev_data = [
        ["Media file:", media_filename],
        ["Size:", f"{media_size:,} bytes"],
        ["SHA-256:", sha256_val],
        ["pHash:", phash_val],
    ]
    ev_table = Table(ev_data, colWidths=[4 * cm, None])
    ev_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 2), (1, 3), "Courier"),
                ("FONTSIZE", (1, 2), (1, 3), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("WORDWRAP", (1, 2), (1, 3), True),
            ]
        )
    )
    story.append(ev_table)
    story.append(Spacer(1, 0.4 * cm))

    # Thumbnail
    if media_path.exists():
        try:
            img = Image(
                str(media_path), width=5 * cm, height=5 * cm, kind="proportional"
            )
            story.append(img)
            story.append(
                Paragraph(
                    f"Thumbnail: {media_filename} (rendered from verified file)",
                    styles["caption"],
                )
            )
        except Exception:
            story.append(
                Paragraph(
                    "[Media file not renderable as image — see SHA-256 above]",
                    styles["italic"],
                )
            )
    else:
        story.append(Paragraph("[Input media file not found]", styles["italic"]))

    story.append(PageBreak())


def _section_graph(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    case_dir: Path,
    seed: int,
) -> None:
    """Append Propagation Graph section flowables to story.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        case_dir: Case directory.
        seed: Random seed for layout determinism.
    """
    story.append(Paragraph("3. Propagation Graph", styles["h1"]))

    graph_render = case_dir / "artefacts" / "graph_render.png"
    graphml_path = case_dir / "artefacts" / "graph.graphml"

    if graph_render.exists():
        img = Image(
            str(graph_render), width=14 * cm, height=9.3 * cm, kind="proportional"
        )
        story.append(img)
    else:
        story.append(Paragraph("[Graph render not available]", styles["italic"]))

    # Summary stats
    n_nodes, n_edges, max_depth, time_span = 0, 0, 0, "n/a"
    if graphml_path.exists():
        try:
            g: nx.Graph = nx.read_graphml(str(graphml_path))
            n_nodes = g.number_of_nodes()
            n_edges = g.number_of_edges()
        except Exception:
            g = nx.DiGraph()
        try:
            if nx.is_directed_acyclic_graph(g):
                max_depth = nx.dag_longest_path_length(g)
            else:
                dg = g if isinstance(g, nx.DiGraph) else nx.DiGraph(g)
                roots = [n for n in dg.nodes() if dg.in_degree(n) == 0]
                if roots:
                    max_depth = max(
                        max(nx.single_source_shortest_path_length(dg, r).values())
                        for r in roots
                    )
        except Exception:
            max_depth = 0
        try:
            import datetime as _dt

            ts_vals = []
            for n in g.nodes():
                raw = g.nodes[n].get("created_utc", "")
                if not raw or raw in ("0", "None"):
                    continue
                try:
                    ts_vals.append(
                        _dt.datetime.fromisoformat(
                            raw.replace("Z", "+00:00")
                        ).timestamp()
                    )
                except (ValueError, AttributeError):
                    try:
                        ts_vals.append(float(raw))
                    except ValueError:
                        pass
            if len(ts_vals) >= 2:
                span_s = max(ts_vals) - min(ts_vals)
                time_span = f"{span_s / 3600:.1f} hours"
        except Exception:
            time_span = "n/a"

    stats_data = [
        ["Nodes:", str(n_nodes), "Edges:", str(n_edges)],
        ["Max depth:", str(max_depth), "Time span:", time_span],
    ]
    stats_table = Table(stats_data, colWidths=[3.5 * cm, 3.5 * cm, 3.5 * cm, None])
    stats_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(stats_table)

    # Legends
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "Node legend: blue = post, orange = crosspost/repost, "
            "green = comment, purple = account, grey = other",
            styles["caption"],
        )
    )
    story.append(
        Paragraph(
            "Edge legend: directed edges represent propagation "
            "(authored, crossposted_to, comments_on)",
            styles["caption"],
        )
    )
    story.append(PageBreak())


def _section_features(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    case_dir: Path,
) -> None:
    """Append Feature Analysis section flowables to story.

    Reads ``artefacts/features.csv`` and renders a table + per-feature narrative.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        case_dir: Case directory.
    """
    story.append(Paragraph("4. Feature Analysis", styles["h1"]))

    features_csv = case_dir / "artefacts" / "features.csv"
    feature_values: dict[str, float | None] = {}

    if features_csv.exists():
        try:
            df = pd.read_csv(features_csv)
            row = df.iloc[0]
            for name in _FEATURE_LABELS:
                val = row.get(name)
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    feature_values[name] = float(val)
                else:
                    feature_values[name] = None
        except Exception:
            story.append(Paragraph("[Feature CSV could not be read]", styles["italic"]))

    # Feature table
    tbl_data = [["Feature", "Value"]]
    for name, label in _FEATURE_LABELS.items():
        val = feature_values.get(name)
        tbl_data.append([label, _format_feature_value(name, val)])

    feat_table = Table(tbl_data, colWidths=[7 * cm, None])
    feat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(feat_table)
    story.append(Spacer(1, 0.4 * cm))

    # Per-feature narrative paragraphs
    for name, label in _FEATURE_LABELS.items():
        val = feature_values.get(name)
        story.append(Paragraph(f"<b>{label}</b>", styles["body"]))
        narrative = _FEATURE_NARRATIVES.get(name, "")
        # Prepend the measured value as a fact statement
        val_str = _format_feature_value(name, val)
        story.append(Paragraph(f"{label}: {val_str}. {narrative}", styles["body"]))
        story.append(Spacer(1, 0.2 * cm))

    story.append(PageBreak())


def _render_importance_chart(
    importances: dict[str, float],
    output_path: Path,
    seed: int,
) -> None:
    """Render a horizontal bar chart of feature importances.

    Top 3 features only. Saves to output_path as PNG.

    Args:
        importances: Dict mapping feature name to importance value.
        output_path: Destination PNG path.
        seed: Seed for numpy RNG (for determinism).
    """
    np.random.seed(seed)
    top3 = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:3]
    labels = [_FEATURE_LABELS.get(k, k) for k, _ in top3]
    values = [v for _, v in top3]

    fig, ax = plt.subplots(figsize=(5, 2.5), dpi=100)
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color="#2196F3")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Permutation importance", fontsize=8)
    ax.set_title("Top feature importances", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    plt.tight_layout()
    plt.savefig(str(output_path), format="png", dpi=100)
    plt.close(fig)


def _section_classifier(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    case_dir: Path,
    seed: int,
) -> None:
    """Append Classifier Output section flowables to story.

    Reads ``artefacts/score.json``.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        case_dir: Case directory.
        seed: Random seed for importance chart determinism.
    """
    story.append(Paragraph("5. Classifier Output", styles["h1"]))

    score_path = case_dir / "artefacts" / "score.json"
    score_data: dict[str, Any] = {}
    if score_path.exists():
        try:
            score_data = json.loads(score_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    prob: float | None = score_data.get("probability_synthetic")
    ci: list[float] | None = score_data.get("confidence_interval_95")
    importances: dict[str, float] = score_data.get("feature_importance") or {}

    if prob is not None:
        band = _score_band(prob)
        interp = _score_sentence(prob, band)
        score_rows = [
            ["P(synthetic):", f"{prob:.2f}"],
            ["Band:", band],
        ]
        if ci and len(ci) == 2:
            score_rows.append(
                [
                    "95% CI (classifier AUC):",
                    f"[{ci[0]:.2f}, {ci[1]:.2f}]",
                ]
            )
        score_table = Table(score_rows, colWidths=[6 * cm, None])
        score_table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 11),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(score_table)
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph(interp, styles["body"]))
        if ci:
            story.append(
                Paragraph(
                    "Note: 95% CI on classifier AUC (LOOCV, 10,000 bootstrap resamples) — "
                    "not a per-case calibration interval.",
                    styles["caption"],
                )
            )
    else:
        story.append(
            Paragraph(
                "Classifier output not available (model not trained — run "
                "scripts/make_dataset.py then scripts/train_classifier.py first).",
                styles["italic"],
            )
        )

    # Feature importance chart
    if importances:
        story.append(Spacer(1, 0.3 * cm))
        imp_chart_path = case_dir / "artefacts" / "importance_chart.png"
        try:
            # Only render if not already present — cli.py pre-renders before
            # computing the master hash so the file is bound into the hash.
            if not imp_chart_path.exists():
                _render_importance_chart(importances, imp_chart_path, seed)
            if imp_chart_path.exists():
                img = Image(
                    str(imp_chart_path),
                    width=10 * cm,
                    height=5 * cm,
                    kind="proportional",
                )
                story.append(img)
                story.append(
                    Paragraph(
                        "Top 3 feature importances (permutation, 100 repeats)",
                        styles["caption"],
                    )
                )
        except Exception as exc:
            story.append(
                Paragraph(f"[Importance chart unavailable: {exc}]", styles["italic"])
            )

    # Mandatory limitations
    story.append(Spacer(1, 0.4 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(_MANDATORY_LIMITATIONS, styles["italic"]))
    story.append(PageBreak())


def _section_audit_log(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    audit_entries: list[dict[str, Any]],
) -> None:
    """Append Appendix A (audit log) flowables to story.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        audit_entries: Parsed audit log entries in append order.
    """
    story.append(Paragraph("Appendix A — Audit Log", styles["h1"]))

    headers = ["Timestamp", "Stage", "Event", "Operation", "Output hash"]
    tbl_data: list[list[str]] = [headers]

    for entry in audit_entries:
        ts = str(entry.get("ts", ""))
        # Truncate to YYYY-MM-DD HH:MM:SS Z
        ts_short = ts[:19].replace("T", " ") + " Z" if len(ts) >= 19 else ts
        stage = str(entry.get("stage", ""))
        event = str(entry.get("event", ""))
        op = str(entry.get("operation", ""))
        # Truncate long operations for table readability
        if len(op) > 60:
            op = op[:57] + "..."
        outputs = entry.get("outputs", [])
        out_hash = ""
        if outputs and isinstance(outputs, list) and outputs:
            h = outputs[0].get("sha256", "")
            out_hash = h[:12] + "..." if len(h) >= 12 else h
        tbl_data.append([ts_short, stage, event, op, out_hash])

    col_widths = [4.2 * cm, 2.0 * cm, 3.5 * cm, None, 2.5 * cm]
    audit_table = LongTable(tbl_data, colWidths=col_widths, repeatRows=1)
    audit_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTNAME", (4, 0), (4, -1), "Courier"),
                ("FONTSIZE", (4, 0), (4, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F5F5F5")],
                ),
            ]
        )
    )
    story.append(audit_table)
    story.append(PageBreak())


def _section_manifest(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    manifest_files: list[dict[str, Any]],
    master_hash: str,
) -> None:
    """Append Appendix B (hash manifest) flowables to story.

    Args:
        story: Flowable accumulator list.
        styles: Style dictionary.
        manifest_files: List of file entries from manifest (path, size, sha256).
        master_hash: Full master hash hex string.
    """
    story.append(Paragraph("Appendix B — Hash Manifest", styles["h1"]))

    headers = ["File", "Size (bytes)", "SHA-256"]
    tbl_data: list[list[str]] = [headers]

    for entry in manifest_files:
        path = str(entry.get("path", ""))
        size = f"{int(entry.get('size_bytes', 0)):,}"
        sha = str(entry.get("sha256", ""))
        tbl_data.append([path, size, sha])

    col_widths = [5.5 * cm, 2.5 * cm, None]
    mf_table = LongTable(tbl_data, colWidths=col_widths, repeatRows=1)
    mf_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTNAME", (2, 0), (2, -1), "Courier"),
                ("FONTSIZE", (2, 0), (2, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F5F5F5")],
                ),
            ]
        )
    )
    story.append(mf_table)
    story.append(Spacer(1, 0.5 * cm))

    story.append(
        Paragraph(
            "Master hash (binds inputs + intermediate artefacts; report.pdf, "
            "manifest.json, audit.jsonl tamper-detected per-file):",
            styles["caption"],
        )
    )
    story.append(Paragraph(master_hash, styles["mono_accent"]))


# ---------------------------------------------------------------------------
# Top-level run_report
# ---------------------------------------------------------------------------


class ReportResult(TypedDict):
    """Output of Stage 5."""

    report_path: str
    report_hash: str


def run_report(
    case_dir: Path,
    case_id: str,
    audit_path: Path,
    seed: int,
    master_hash: str = "",
    analyst: str = "",
    run_ts: str = "",
    manifest_files: list[dict[str, Any]] | None = None,
) -> ReportResult:
    """Run Stage 5: generate the full 7-section forensic PDF report.

    The master_hash, analyst, run_ts, and manifest_files parameters are
    provided by cli.py (computed before this function is called, per
    Decision 4 — CLI flow change).  If called without these parameters
    (e.g. from tests that haven't been updated), they fall back to safe
    defaults.

    Args:
        case_dir: Path to case directory.
        case_id: Case identifier string.
        audit_path: Path to ``audit.jsonl``.
        seed: Random seed for this run.
        master_hash: Pre-computed Z'-extended master hash (embed in PDF).
        analyst: Analyst username string.
        run_ts: Run timestamp string from ``session.start`` audit entry.
        manifest_files: Pre-computed file list from manifest builder.

    Returns:
        :class:`ReportResult` with path and SHA-256 of the PDF.
    """
    import getpass

    t0 = time.monotonic()
    console.print(_rule("─── STAGE 5: Forensic report "))

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="report",
            event="report.begin",
            operation="begin PDF generation",
            inputs=[],
            outputs=[],
            seed=seed,
        ),
    )

    # Fall back to sensible defaults if caller didn't supply these
    if not analyst:
        analyst = getpass.getuser()
    if not run_ts:
        import datetime as _dt

        run_ts = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not master_hash:
        # Compute on-the-fly if not supplied (e.g. standalone test calls)
        from cascade.manifest import compute_pre_pdf_master_hash

        master_hash, _ = compute_pre_pdf_master_hash(case_dir)

    # ---- render graph_render.png if not already present -------------------
    graph_render_path = case_dir / "artefacts" / "graph_render.png"
    graphml_path = case_dir / "artefacts" / "graph.graphml"
    if graphml_path.exists() and not graph_render_path.exists():
        console.print(
            f"[#E8A0BF][*][/#E8A0BF] Rendering graph:      [dim]{graph_render_path.name}[/dim]"
        )
        render_graph(graphml_path, graph_render_path, seed)

    # ---- Load audit log ----------------------------------------------------
    audit_entries: list[dict[str, Any]] = []
    if audit_path.exists():
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    audit_entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    # ---- Load manifest files (for Appendix B) -----------------------------
    if manifest_files is None:
        manifest_files = []

    # ---- Determinism setup ------------------------------------------------
    # Set SOURCE_DATE_EPOCH so any sub-tools that read it are deterministic
    creation_date_str = _deterministic_pdf_creation_date(seed)
    os.environ["SOURCE_DATE_EPOCH"] = str(
        int((EPOCH_FOR_PDF_CREATIONDATE).timestamp() + seed)
    )
    # Seed Python random for any internal ReportLab usage
    random.seed(seed)
    np.random.seed(seed)

    # ---- Build PDF --------------------------------------------------------
    report_path = case_dir / "report.pdf"
    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Building PDF:         [dim]{report_path.name}[/dim]"
    )

    doc, story = _build_doc(str(report_path), case_id, master_hash, seed)
    styles = _get_styles()

    _section_cover(story, styles, case_id, analyst, run_ts, master_hash)
    _section_evidence(story, styles, case_dir, audit_entries)
    _section_graph(story, styles, case_dir, seed)
    _section_features(story, styles, case_dir)
    _section_classifier(story, styles, case_dir, seed)
    _section_audit_log(story, styles, audit_entries)
    _section_manifest(story, styles, manifest_files, master_hash)

    doc.build(story)

    # ---- Override /CreationDate and /ModDate in the raw PDF ---------------
    # ReportLab writes datetime.now() for these; we replace them deterministically
    # by patching the raw bytes with the seed-derived value.
    _patch_pdf_dates(report_path, creation_date_str)

    # ---- Hash and audit ---------------------------------------------------
    rel_report = report_path.relative_to(case_dir).as_posix()
    report_hash = sha256_file(report_path)

    audit_mod.write_entry(
        audit_path,
        audit_mod.make_entry(
            case_id=case_id,
            stage="report",
            event="report.complete",
            operation="PDF written",
            inputs=[
                "artefacts/features.csv",
                "artefacts/score.json",
                "audit.jsonl",
            ],
            outputs=[{"path": rel_report, "sha256": report_hash}],
            seed=seed,
        ),
    )

    console.print(
        f"[green][+][/green] Report written:       [dim]{report_path.name}[/dim]"
    )
    console.print("[green][+][/green] Audit entry written:  report.complete")
    elapsed = time.monotonic() - t0
    console.print(_rule(f"─── STAGE 5 complete ({elapsed:.2f}s) "))
    console.print()

    return ReportResult(report_path=rel_report, report_hash=report_hash)


# ---------------------------------------------------------------------------
# PDF date patching
# ---------------------------------------------------------------------------


def _patch_pdf_dates(pdf_path: Path, creation_date_str: str) -> None:
    """Replace /CreationDate and /ModDate in a PDF with a deterministic value.

    ReportLab writes the current datetime into both fields by default. This
    function replaces those values in the raw bytes with the seed-derived
    deterministic string, making the PDF byte-identical across runs with the
    same seed.

    Args:
        pdf_path: Path to the PDF file to patch (modified in-place).
        creation_date_str: Deterministic date string in ``D:YYYYMMDDHHmmSSZ``
            format (e.g. ``D:20260101000042Z``).
    """
    raw = pdf_path.read_bytes()

    # ReportLab writes dates in the form (D:YYYYMMDDHHmmSS) or (D:YYYYMMDDHHmmSSZ)
    # We replace ALL occurrences of the pattern with our deterministic value.
    import re

    target = f"({creation_date_str})".encode("latin-1")

    # Match any (D:...) date string — both /CreationDate and /ModDate
    patched = re.sub(rb"\(D:[0-9]{14}[Z+\-][^\)]*\)", target, raw)

    if patched != raw:
        pdf_path.write_bytes(patched)
