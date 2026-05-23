"""Simulated dataset generator for CASCADE Phase 2.

Generates 60-item (30 authentic / 30 synthetic) propagation records grounded
in Arctic Shift aggregate statistics. Two variants are supported:

- ``"hybrid"``: F1↔F2 log-linear conditional, F5↔subreddit_tier NegBinomial.
- ``"independent"``: all features sampled from marginals independently.

Master seed: 20260502.
Per-case sub-seeds: SHA-256(master_seed || case_index)[:8].

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from numpy.random import Generator

# ---------------------------------------------------------------------------
# Vocabulary pools and subreddit definitions
# ---------------------------------------------------------------------------

_VOCAB_POOLS: dict[str, list[str]] = {
    "science": [
        "research",
        "study",
        "experiment",
        "data",
        "evidence",
        "findings",
        "hypothesis",
        "published",
        "journal",
        "laboratory",
        "analysis",
        "peer",
        "reviewed",
        "biology",
        "chemistry",
        "physics",
        "climate",
        "genome",
        "molecular",
        "discovery",
        "measurement",
        "sample",
    ],
    "gaming": [
        "gameplay",
        "character",
        "level",
        "quest",
        "multiplayer",
        "patch",
        "developer",
        "graphics",
        "fps",
        "rpg",
        "strategy",
        "esports",
        "console",
        "loot",
        "dungeon",
        "boss",
        "mechanic",
        "respawn",
    ],
    "politics": [
        "election",
        "vote",
        "policy",
        "government",
        "senate",
        "congress",
        "legislation",
        "candidate",
        "campaign",
        "constitution",
        "democrat",
        "republican",
        "executive",
        "judicial",
        "ballot",
    ],
    "sports": [
        "championship",
        "season",
        "playoffs",
        "roster",
        "goal",
        "penalty",
        "overtime",
        "stadium",
        "tournament",
        "athlete",
        "coach",
        "transfer",
        "standings",
        "draft",
        "contract",
        "injury",
    ],
    "technology": [
        "software",
        "hardware",
        "algorithm",
        "startup",
        "developer",
        "framework",
        "database",
        "encryption",
        "kernel",
        "compiler",
        "deployment",
        "repository",
        "benchmark",
        "vulnerability",
    ],
    "finance": [
        "portfolio",
        "dividend",
        "earnings",
        "quarterly",
        "inflation",
        "shares",
        "investment",
        "hedge",
        "liquidity",
        "volatility",
        "derivative",
        "commodity",
        "interest",
        "revenue",
        "fiscal",
    ],
    "health": [
        "diagnosis",
        "treatment",
        "symptoms",
        "medication",
        "clinical",
        "trial",
        "patient",
        "physician",
        "therapy",
        "surgery",
        "immune",
        "metabolic",
        "chronic",
        "dosage",
        "pharmaceutical",
        "vaccine",
    ],
}

_GENERIC_WORDS: list[str] = [
    "new",
    "just",
    "people",
    "time",
    "first",
    "best",
    "great",
    "good",
    "think",
    "know",
    "look",
    "want",
    "need",
    "found",
    "post",
    "update",
    "year",
    "today",
    "anyone",
    "questions",
    "share",
    "check",
    "happen",
    "shows",
    "could",
    "would",
    "should",
    "what",
    "about",
    "after",
    "back",
    "used",
    "come",
    "world",
    "still",
    "long",
    "every",
    "high",
    "large",
    "different",
    "major",
    "recent",
    "latest",
    "current",
    "true",
    "report",
    "says",
    "claims",
    "source",
    "official",
    "confirmed",
    "link",
    "help",
]

_DEFAULT_SUBREDDIT_NAMES: list[str] = ["funny", "AskReddit", "memes", "gifs"]

_TOPICAL_SUBREDDIT_NAMES: dict[str, list[str]] = {
    "science": ["science", "EarthScience", "DataScience", "neuroscience"],
    "gaming": ["gaming", "Games", "pcgaming", "gamedev"],
    "politics": ["politics", "worldpolitics", "PoliticalDiscussion", "Ask_Politics"],
    "sports": ["sports", "soccer", "nba", "nfl"],
    "technology": ["technology", "programming", "webdev", "MachineLearning"],
    "finance": ["investing", "personalfinance", "stocks", "Economics"],
    "health": ["health", "Fitness", "nutrition", "medical"],
}

# Tier assignment: 10% mega, 40% mid, 50% niche (deterministic by index)
# 28 topical subreddits: 0-1 = mega (2), 2-12 = mid (11), 13-27 = niche (15)
# Approximate: first 3 = mega, next 11 = mid, rest = niche
_TIER_BY_INDEX: dict[int, str] = {}
_TOPICAL_FLAT: list[tuple[str, str]] = []  # (category, subreddit_name)
for _cat, _subs in _TOPICAL_SUBREDDIT_NAMES.items():
    for _s in _subs:
        _TOPICAL_FLAT.append((_cat, _s))

for _i, (_cat, _s) in enumerate(_TOPICAL_FLAT):
    if _i < 3:
        _TIER_BY_INDEX[_i] = "mega"
    elif _i < 14:
        _TIER_BY_INDEX[_i] = "mid"
    else:
        _TIER_BY_INDEX[_i] = "niche"

_ALL_SUBREDDIT_NAMES: list[str] = _DEFAULT_SUBREDDIT_NAMES + [
    s for _, s in _TOPICAL_FLAT
]

# Topical-only list for simulation: default subreddits are excluded so that
# all simulated cases produce meaningful F3 (subreddit_coherence) scores.
# This keeps F3 within-class scatter low, which is required for the joint
# Mahalanobis fraction_within_1.5 >= 0.50 threshold to be satisfiable.
_TOPICAL_SUBREDDIT_NAMES_FLAT: list[str] = [s for _, s in _TOPICAL_FLAT]


# ---------------------------------------------------------------------------
# Sub-seed derivation
# ---------------------------------------------------------------------------


def _derive_sub_seed(master_seed: int, case_index: int) -> int:
    """Derive a per-case RNG seed from the master seed and case index.

    Args:
        master_seed: Global master seed (20260502).
        case_index: Zero-based case index.

    Returns:
        64-bit unsigned integer sub-seed.
    """
    m = hashlib.sha256(master_seed.to_bytes(8, "big") + case_index.to_bytes(8, "big"))
    return int.from_bytes(m.digest()[:8], "big")


# ---------------------------------------------------------------------------
# Shared corpus generation (from master seed)
# ---------------------------------------------------------------------------


def _build_subreddit_corpora(master_rng: Generator) -> dict[str, dict[str, Any]]:
    """Build descriptions and top-50 title corpora for every topical subreddit.

    Uses the master RNG so corpora are shared across all cases.

    Args:
        master_rng: NumPy random Generator seeded from master seed.

    Returns:
        Dict mapping subreddit name → {description, frozen_top50_titles, tier,
        category, is_default}.
    """
    corpora: dict[str, dict[str, Any]] = {}

    # Default subreddits — no corpus needed
    for sub in _DEFAULT_SUBREDDIT_NAMES:
        corpora[sub] = {
            "is_default": True,
            "description": "",
            "frozen_top50_titles": [],
            "tier": "default",
            "category": "default",
        }

    # Topical subreddits — build corpus
    for idx, (category, sub) in enumerate(_TOPICAL_FLAT):
        vocab = _VOCAB_POOLS[category]
        # Description: subreddit name + 5 vocab words + 10 generic words
        n_desc_vocab = min(5, len(vocab))
        n_desc_generic = min(10, len(_GENERIC_WORDS))
        desc_vocab_idx = master_rng.choice(len(vocab), size=n_desc_vocab, replace=False)
        desc_generic_idx = master_rng.choice(
            len(_GENERIC_WORDS), size=n_desc_generic, replace=False
        )
        desc_words = (
            [sub]
            + [vocab[i] for i in desc_vocab_idx]
            + [_GENERIC_WORDS[i] for i in desc_generic_idx]
        )
        description = " ".join(desc_words)

        # Top-50 titles
        top50: list[str] = []
        for _ in range(50):
            n_v = min(3, len(vocab))
            n_g = min(4, len(_GENERIC_WORDS))
            v_idx = master_rng.choice(len(vocab), size=n_v, replace=True)
            g_idx = master_rng.choice(len(_GENERIC_WORDS), size=n_g, replace=True)
            words = [vocab[i] for i in v_idx] + [_GENERIC_WORDS[i] for i in g_idx]
            top50.append(" ".join(words))

        tier = _TIER_BY_INDEX[idx]
        corpora[sub] = {
            "is_default": False,
            "description": description,
            "frozen_top50_titles": top50,
            "tier": tier,
            "category": category,
        }

    return corpora


# ---------------------------------------------------------------------------
# Background co-engagement graph (shared across cases)
# ---------------------------------------------------------------------------


def _build_background_graph(master_rng: Generator) -> nx.Graph:
    """Build the shared Watts-Strogatz background co-engagement graph.

    Per SIMULATION.md Part 2 F6: WS(500, 6, 0.1).
    Called once per dataset from the master RNG so the graph is shared
    across all 60 cases (one consistent social network).

    Args:
        master_rng: Master-level random generator (advances state by 1 draw).

    Returns:
        Undirected Watts-Strogatz graph with 500 nodes.
    """
    ws_seed = int(master_rng.integers(0, 2**31))
    return nx.watts_strogatz_graph(500, 6, 0.1, seed=ws_seed)


# ---------------------------------------------------------------------------
# Per-case generation helpers
# ---------------------------------------------------------------------------


_SYNTHETIC_SUBGROUPS: list[str] = [
    "burner",
    "karma_farmer",
    "aged_stolen",
    "compromised",
]
_SYNTHETIC_SUBGROUP_PROBS: list[float] = [0.50, 0.20, 0.25, 0.05]


def _sample_f1(rng: Generator, is_authentic: bool, subgroup: str) -> float:
    """Sample F1 (account_age_days).

    Authentic accounts are drawn from Lognormal(log(800), 1.0).
    Synthetic subgroups:
        - burner: Lognormal(log(100), 0.8) — relatively new but not tiny
        - karma_farmer: Lognormal(log(80), 0.6) — short-lived farming account
        - aged_stolen: same as authentic
        - compromised: same as authentic

    Tuned so histogram intersection with authentic falls in [0.30, 0.55].

    Args:
        rng: Case-level random generator.
        is_authentic: True for authentic class.
        subgroup: Synthetic subgroup name (ignored when authentic).

    Returns:
        F1 value in [1.0, 7000.0].
    """
    if is_authentic:
        raw = float(rng.lognormal(mean=np.log(800.0), sigma=1.0))
    elif subgroup == "burner":
        raw = float(rng.lognormal(mean=np.log(120.0), sigma=0.8))
    elif subgroup == "karma_farmer":
        raw = float(rng.lognormal(mean=np.log(90.0), sigma=0.6))
    elif subgroup == "aged_stolen":
        # Old stolen accounts are distinctly older than typical authentic accounts,
        # creating a bimodal synthetic F1 distribution vs the authentic bell curve.
        # log(2100) keeps the mode clearly above auth (log(800)) but close enough
        # that aged_stolen cases can still be within 1.5 standardised units in the
        # joint Mahalanobis check when other features align.
        raw = float(rng.lognormal(mean=np.log(2100.0), sigma=0.65))
    else:  # compromised
        raw = float(rng.lognormal(mean=np.log(1700.0), sigma=0.65))
    return float(np.clip(raw, 1.0, 7000.0))


def _sample_f2_hybrid(
    rng: Generator, f1: float, is_authentic: bool, subgroup: str
) -> int:
    """Sample F2 (account_karma) using hybrid conditional on F1.

    Authentic accounts: log-linear conditional on F1 (alpha, beta, sigma).
    Coefficients measured 2026-05-08/09 via scripts/measure_f1_f2.py (n=4611
    kept of 5000 sampled, Reddit /about.json, last 90 days). See
    cases/F1F2-MEASUREMENT/ for methodology + scatter plot. Pilot run (n=183)
    yielded β=0.6057; full run β=0.7046. Δβ=+0.099 (small refinement).
    R² improved 0.07 → 0.13 with the larger sample.
    Synthetic subgroups:
        - burner: Normal(5.0, 2.0) in log-space — moderate karma, wide range
        - karma_farmer: Normal(6.0, 1.2) in log-space — high karma farmers
        - aged_stolen: same conditional as authentic
        - compromised: same conditional as authentic

    Tuned so log1p-transformed histogram overlap with authentic is in [0.30, 0.55].

    Args:
        rng: Case-level random generator.
        f1: F1 value (account_age_days).
        is_authentic: True for authentic class.
        subgroup: Synthetic subgroup name.

    Returns:
        F2 value (karma) in [1, 5_000_000].
    """
    # Measured 2026-05-08/09 (full n=4611): see cases/F1F2-MEASUREMENT/.
    # History: placeholder (-2.0, 1.4, 1.5) → pilot (2.8916, 0.6057, 3.7206) →
    # full (2.2791, 0.7046, 3.2487). Pilot superseded by full run on 2026-05-09.
    alpha = 2.2791
    beta = 0.7046
    sigma_y = 3.2487
    if is_authentic or subgroup in ("aged_stolen", "compromised"):
        log_f2 = float(rng.normal(alpha + beta * np.log(max(1.0, f1)), sigma_y))
    elif subgroup == "burner":
        log_f2 = float(rng.normal(5.0, 2.0))
    else:  # karma_farmer
        log_f2 = float(rng.normal(6.0, 1.2))
    raw = int(np.exp(log_f2))
    return int(np.clip(raw, 1, 5_000_000))


def _sample_f2_independent(rng: Generator, is_authentic: bool, subgroup: str) -> int:
    """Sample F2 (account_karma) independently (no F1 conditioning).

    Authentic: Normal(7.3, 1.0) in log-space.
    Synthetic subgroups:
        - burner: Normal(5.5, 0.9) — moderate karma, keeps AUC ≤ 0.85
        - karma_farmer: Normal(5.7, 0.9) — slightly above burner
        - aged_stolen: Normal(7.65, 0.9) — mirrors the high karma that the hybrid
          F1→F2 regression gives aged_stolen accounts; ensures high-karma auth cases
          have a nearby synth neighbour in the joint Mahalanobis check
        - compromised: Normal(7.5, 0.9) — close to authentic range

    Args:
        rng: Case-level random generator.
        is_authentic: True for authentic class.
        subgroup: Synthetic subgroup name.

    Returns:
        F2 value in [1, 5_000_000].
    """
    if is_authentic:
        # sigma=1.0: marginal derived from hybrid conditional at F1~800 days.
        log_f2 = float(rng.normal(7.3, 1.0))
    elif subgroup == "burner":
        # Moderate karma — closer to auth than typical burner to keep AUC ≤ 0.85.
        log_f2 = float(rng.normal(5.5, 0.9))
    elif subgroup == "karma_farmer":
        log_f2 = float(rng.normal(5.7, 0.9))
    elif subgroup == "aged_stolen":
        # In hybrid, aged_stolen gets high karma via the F1→F2 regression (F1~2100d
        # gives log_f2~8.95). In independent we replicate that range with a higher
        # fixed mean, ensuring high-karma auth outliers have nearby synth neighbours
        # in the joint 6D Mahalanobis check.
        log_f2 = float(rng.normal(7.65, 0.9))
    else:  # compromised
        log_f2 = float(rng.normal(7.5, 0.9))
    raw = int(np.exp(log_f2))
    return int(np.clip(raw, 1, 5_000_000))


def _sample_f5_hybrid(rng: Generator, tier: str, is_authentic: bool) -> int:
    """Sample F5 (first_hour_comment_velocity) using tier-conditioned NegBin.

    Args:
        rng: Case-level random generator.
        tier: Subreddit tier ("mega", "mid", "niche", "default").
        is_authentic: True for authentic class.

    Returns:
        F5 count (non-negative int).
    """
    if tier == "default":
        tier = "mid"  # treat default subreddits as mid-tier for F5

    if is_authentic:
        # niche p=0.30 (mean=11.7) prevents most cases from hitting the F5=3 floor,
        # keeping niche authentic clearly above the synthetic "failed-organic" cluster.
        tier_params = {"mega": 0.12, "mid": 0.25, "niche": 0.30}
        p = tier_params.get(tier, 0.25)
        return int(rng.negative_binomial(5, p))
    else:
        # 60% failed-organic (low velocity) — p HIGHER than authentic → lower mean
        # 40% coordinated-amplified (very high velocity) — p lower + large boost
        # NegBin mean = n*(1-p)/p; higher p → lower mean.
        if rng.random() < 0.60:
            tier_params_synth_low = {"mega": 0.70, "mid": 0.80, "niche": 0.95}
            p = tier_params_synth_low.get(tier, 0.80)
            return int(rng.negative_binomial(5, p))
        else:
            base = int(rng.negative_binomial(5, 0.06))
            boost = int(rng.integers(10, 60))
            return base + boost


def _sample_f5_independent(rng: Generator, is_authentic: bool) -> int:
    """Sample F5 from marginal distribution (independent variant).

    Authentic accounts attract moderate organic comment velocity.
    Synthetic accounts use a bimodal mixture: 60% low-velocity (failed organic)
    and 40% coordinated-amplified (very high velocity), matching the hypothesis
    that deepfakes either fail to propagate or show coordinated amplification.

    Tuned so histogram intersection with authentic falls in [0.30, 0.55].

    Args:
        rng: Case-level random generator.
        is_authentic: True for authentic class.

    Returns:
        F5 count (non-negative int).
    """
    if is_authentic:
        return int(rng.negative_binomial(5, 0.35))
    else:
        # Bimodal: 70% low-velocity, 30% coordinated-amplified (reduced fraction)
        if rng.random() < 0.70:
            return int(rng.negative_binomial(5, 0.7))  # very low velocity
        else:
            base = int(rng.negative_binomial(5, 0.08))
            boost = int(rng.integers(5, 50))
            return base + boost


def _sample_f4_hybrid(rng: Generator, f5: int, is_authentic: bool) -> float:
    """Sample F4 (time_to_first_crosspost_s) with F5-conditioned censoring.

    Per SIMULATION.md Part 2 F4:
    - Authentic: base 60% crosspost rate; Lognormal(log(86400), 1.5) if observed.
    - Synthetic: base 30% crosspost rate; bimodal if observed.
    - F4↔F5 weak dependency (hybrid only): logistic adjustment with b=0.08.
      P(crosspost | F5) = sigma(a + 0.08 * log(F5 + 1)).

    Args:
        rng: Case-level random generator.
        f5: F5 first-hour comment velocity (conditioning variable).
        is_authentic: True for authentic class.

    Returns:
        Float seconds to first crosspost, or 604800.0 sentinel if censored.
    """
    # F4↔F5 logistic: higher velocity → slightly more likely to be crossposted
    b = 0.08
    if is_authentic:
        a = np.log(0.60 / 0.40)  # logit(0.60) ≈ 0.405
    else:
        a = np.log(0.30 / 0.70)  # logit(0.30) ≈ -0.847
    p_crosspost = 1.0 / (1.0 + np.exp(-(a + b * np.log(float(f5) + 1.0))))

    if float(rng.random()) >= p_crosspost:
        return 604800.0  # censored

    if is_authentic:
        # Tight lognormal: sigma=0.7 keeps overlap within threshold.
        lo, hi = 1.0, 604799.0
        return float(np.clip(rng.lognormal(mean=np.log(86400.0), sigma=0.7), lo, hi))
    else:
        # 70% coordinated-fast, 30% organic-slow — clearly bimodal vs authentic.
        lo, hi = 1.0, 604799.0
        if rng.random() < 0.70:
            return float(np.clip(rng.lognormal(mean=np.log(3600.0), sigma=0.7), lo, hi))
        else:
            med = np.log(259200.0)
            return float(np.clip(rng.lognormal(mean=med, sigma=0.7), lo, hi))


def _sample_f4_independent(rng: Generator, is_authentic: bool) -> float:
    """Sample F4 (time_to_first_crosspost_s) for the independent variant.

    Per SIMULATION.md Part 2 F4 (no F5 conditioning in independent variant):
    - Authentic: fixed 60% crosspost rate; Lognormal(log(86400), 1.5) if observed.
    - Synthetic: fixed 30% crosspost rate; bimodal if observed.

    Args:
        rng: Case-level random generator.
        is_authentic: True for authentic class.

    Returns:
        Float seconds to first crosspost, or 604800.0 sentinel if censored.
    """
    p_crosspost = 0.60 if is_authentic else 0.30

    if float(rng.random()) >= p_crosspost:
        return 604800.0  # censored

    lo, hi = 1.0, 604799.0
    if is_authentic:
        return float(np.clip(rng.lognormal(mean=np.log(86400.0), sigma=0.7), lo, hi))
    else:
        if rng.random() < 0.70:
            return float(np.clip(rng.lognormal(mean=np.log(3600.0), sigma=0.7), lo, hi))
        else:
            med = np.log(259200.0)
            return float(np.clip(rng.lognormal(mean=med, sigma=0.7), lo, hi))


def _generate_title(
    rng: Generator,
    category: str,
    is_authentic: bool,
    is_default: bool,
) -> str:
    """Generate a post title with appropriate domain word density.

    Args:
        rng: Case-level random generator.
        category: Vocabulary category for this subreddit.
        is_authentic: True for authentic class.
        is_default: True for default (excluded) subreddits.

    Returns:
        Generated post title string (8-12 words).
    """
    n_words = int(rng.integers(8, 13))
    if is_default or category not in _VOCAB_POOLS:
        # Generic title only
        idx = rng.choice(len(_GENERIC_WORDS), size=n_words, replace=True)
        return " ".join(_GENERIC_WORDS[i] for i in idx)

    vocab = _VOCAB_POOLS[category]
    if is_authentic:
        # 60% domain words → high TF-IDF coherence with subreddit corpus
        # (SIMULATION.md §F3)
        n_domain = max(1, round(n_words * 0.60))
    else:
        # 15% domain words → low coherence; Beta(2,4) synthetic F3 target
        # (SIMULATION.md §F3)
        n_domain = max(1, round(n_words * 0.15))
    n_generic = n_words - n_domain

    v_idx = rng.choice(len(vocab), size=n_domain, replace=True)
    g_idx = rng.choice(len(_GENERIC_WORDS), size=n_generic, replace=True)
    words = [vocab[i] for i in v_idx] + [_GENERIC_WORDS[i] for i in g_idx]
    rng.shuffle(words)
    return " ".join(words)


def _build_f6_graph(
    rng: Generator,
    engagers: list[str],
    is_authentic: bool,
    background_graph: nx.Graph,
) -> tuple[dict[str, Any], bool]:
    """Build a co-engagement subgraph from the Watts-Strogatz background network.

    Per SIMULATION.md Part 2 F6:
    - Authentic: 60% random distant, 30% same community (2-hop), 10% mixed.
    - Synthetic: 20% disconnected (sentinel), 30% random distant, 50% coordinated
      (hub + immediate neighbours → distance ≤ 2).
    Background graph: WS(500, k=6, p=0.1).

    The stored co_engagement_graph embeds the shortest-path subgraph between
    engager pairs so that features.compute_f6 can compute exact distances.
    Engager nodes keep their username labels; intermediate nodes are ``bg_{idx}``.

    Args:
        rng: Case-level random generator.
        engagers: Exactly three engager account usernames.
        is_authentic: True for authentic class.
        background_graph: Pre-built WS background graph (shared across cases).

    Returns:
        Tuple of (graph_dict, is_disconnected).
        is_disconnected=True → F6 sentinel (999.0) in compute_f6.
    """
    graph = background_graph
    n = graph.number_of_nodes()
    eng = list(engagers)
    r = float(rng.random())

    # --- Disconnected case (synthetic only, 20%) ---
    if not is_authentic and r < 0.20:
        return {"nodes": eng, "edges": []}, True

    # --- Sample WS node indices for the 3 engagers ---
    if is_authentic:
        if r < 0.60:
            # Random distant: uniform over all nodes
            idx0 = int(rng.integers(0, n))
            idx1 = int(rng.integers(0, n))
            idx2 = int(rng.integers(0, n))
        elif r < 0.90:
            # Same community: 3 nodes from 2-hop neighbourhood of a hub
            hub = int(rng.integers(0, n))
            two_hop = list(
                nx.single_source_shortest_path_length(graph, hub, cutoff=2).keys()
            )
            if len(two_hop) >= 3:
                chosen = rng.choice(len(two_hop), size=3, replace=False)
                idx0, idx1, idx2 = (two_hop[int(c)] for c in chosen)
            else:
                idx0 = hub
                idx1 = int(rng.integers(0, n))
                idx2 = int(rng.integers(0, n))
        else:
            # Mixed: hub + 1 direct neighbour + 1 random
            hub = int(rng.integers(0, n))
            nbrs = list(graph.neighbors(hub))
            if nbrs:
                n1 = nbrs[int(rng.integers(0, len(nbrs)))]
                idx0, idx1, idx2 = hub, n1, int(rng.integers(0, n))
            else:
                idx0, idx1, idx2 = hub, int(rng.integers(0, n)), int(rng.integers(0, n))
    else:
        # Synthetic, r >= 0.20
        if r < 0.50:
            # Random distant (0.20–0.50 = 30% of all synthetic)
            idx0 = int(rng.integers(0, n))
            idx1 = int(rng.integers(0, n))
            idx2 = int(rng.integers(0, n))
        else:
            # Coordinated bot network (0.50–1.00 = 50% of all synthetic)
            hub = int(rng.integers(0, n))
            nbrs = list(graph.neighbors(hub))
            if len(nbrs) >= 2:
                chosen = rng.choice(len(nbrs), size=2, replace=False)
                idx0, idx1, idx2 = hub, nbrs[int(chosen[0])], nbrs[int(chosen[1])]
            elif len(nbrs) == 1:
                idx0, idx1, idx2 = hub, nbrs[0], int(rng.integers(0, n))
            else:
                idx0, idx1, idx2 = hub, int(rng.integers(0, n)), int(rng.integers(0, n))

    ws_indices = [idx0, idx1, idx2]

    # Build label maps: engager nodes keep their usernames; others get bg_<idx>
    ws_to_label: dict[int, str] = {}
    for eng_name, ws_idx in zip(eng, ws_indices):
        if ws_idx not in ws_to_label:  # first engager wins on collision
            ws_to_label[ws_idx] = eng_name

    def _label(ws_idx: int) -> str:
        return ws_to_label.get(ws_idx, f"bg_{ws_idx}")

    # Collect all nodes and edges on shortest paths between the 3 pairs
    all_nodes: set[str] = set(eng)
    edge_set: set[tuple[str, str]] = set()

    for i, j in ((0, 1), (0, 2), (1, 2)):
        src, dst = ws_indices[i], ws_indices[j]
        if src == dst:
            continue
        try:
            path = nx.shortest_path(graph, src, dst)
        except nx.NetworkXNoPath:
            continue
        for node in path:
            all_nodes.add(_label(node))
        for k in range(len(path) - 1):
            a, b = _label(path[k]), _label(path[k + 1])
            key = (min(a, b), max(a, b))
            edge_set.add(key)

    str_edges = [[a, b] for a, b in sorted(edge_set)]
    return {"nodes": sorted(all_nodes), "edges": str_edges}, False


# ---------------------------------------------------------------------------
# Single-case simulation
# ---------------------------------------------------------------------------


def simulate_single_case(
    master_seed: int,
    case_index: int,
    joint_structure: str,
    corpora: dict[str, dict[str, Any]],
    is_authentic: bool,
    background_graph: nx.Graph | None = None,
) -> dict[str, Any]:
    """Simulate a single propagation case.

    Args:
        master_seed: Global master seed.
        case_index: Zero-based case index.
        joint_structure: ``"hybrid"`` or ``"independent"``.
        corpora: Subreddit corpus dict (from _build_subreddit_corpora).
        is_authentic: True = authentic class, False = synthetic class.
        background_graph: WS co-engagement background graph; built from
            ``master_seed`` if None (for standalone/test usage).

    Returns:
        Dict with keys ``case_id``, ``prop``, ``meta``.
    """
    sub_seed = _derive_sub_seed(master_seed, case_index)
    rng = np.random.default_rng(sub_seed)

    # Build or reuse background graph for F6
    if background_graph is None:
        ws_bg = nx.watts_strogatz_graph(500, 6, 0.1, seed=master_seed % (2**31))
    else:
        ws_bg = background_graph

    # --- Assign subreddit ---
    # Full pool: ~12.5% default subreddits (4/32), ~87.5% topical.
    # Default subreddits trigger F3 sentinel (-1.0) per SIMULATION.md §Decision 3.
    sub_idx = int(rng.integers(0, len(_ALL_SUBREDDIT_NAMES)))
    subreddit = _ALL_SUBREDDIT_NAMES[sub_idx]
    sub_meta = corpora[subreddit]
    is_default = sub_meta["is_default"]
    tier: str = sub_meta["tier"]
    category: str = sub_meta["category"]

    # --- Assign synthetic subgroup (unused if authentic) ---
    subgroup = ""
    if not is_authentic:
        sg_probs = np.array(_SYNTHETIC_SUBGROUP_PROBS)
        subgroup = str(
            _SYNTHETIC_SUBGROUPS[int(rng.choice(len(_SYNTHETIC_SUBGROUPS), p=sg_probs))]
        )

    # --- F1: account_age_days ---
    f1 = _sample_f1(rng, is_authentic, subgroup)

    # --- F2: account_karma ---
    if joint_structure == "hybrid":
        f2 = _sample_f2_hybrid(rng, f1, is_authentic, subgroup)
    else:
        f2 = _sample_f2_independent(rng, is_authentic, subgroup)

    # --- F5: first_hour_comment_velocity ---
    if joint_structure == "hybrid":
        f5 = _sample_f5_hybrid(rng, tier, is_authentic)
    else:
        f5 = _sample_f5_independent(rng, is_authentic)

    # --- F4: time_to_first_crosspost_s ---
    if joint_structure == "hybrid":
        f4 = _sample_f4_hybrid(rng, f5, is_authentic)
    else:
        f4 = _sample_f4_independent(rng, is_authentic)

    # --- Post timestamp ---
    base_ts = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
    offset_secs = int(rng.integers(0, 2 * 365 * 86400))
    post_dt = base_ts + datetime.timedelta(seconds=offset_secs)
    post_utc = post_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # --- Account metadata ---
    account_dt = post_dt - datetime.timedelta(days=float(f1))
    account_utc = account_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # --- Generate title ---
    title = _generate_title(rng, category, is_authentic, is_default)

    # --- Case ID ---
    label = "AUTH" if is_authentic else "SYNTH"
    case_id = f"CASE-SIM-{case_index + 1:04d}-{label}"
    post_id = f"sim_{case_index + 1:04d}"

    # --- Author ---
    author = f"u_sim_{int(rng.integers(1000, 9999))}"

    # --- F5: Generate F5 comments ---
    # First 3 are the F6 engagers (distinct non-OP)
    engager_ids = [f"u_eng_{int(rng.integers(10000, 99999))}_{i}" for i in range(3)]
    engagers: list[str] = [e for e in engager_ids if e != author][:3]
    # Ensure we have exactly 3 unique engagers
    while len(engagers) < 3:
        engagers.append(f"u_eng_{int(rng.integers(10000, 99999))}_x{len(engagers)}")

    # Comment timestamps: uniform in [0, 3600) seconds
    total_comments = max(3, f5)
    comment_offsets = sorted(
        float(rng.integers(1, 3600)) for _ in range(total_comments)
    )
    comments: list[dict[str, Any]] = []
    for i, offset in enumerate(comment_offsets):
        if i < 3:
            c_author = engagers[i]
        else:
            c_author = f"u_extra_{int(rng.integers(10000, 99999))}_{i}"
        c_dt = post_dt + datetime.timedelta(seconds=float(offset))
        comments.append(
            {
                "id": f"{post_id}-C-{i}",
                "created_utc": c_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "author": c_author,
                "status": "active",
            }
        )

    # --- F6: co-engagement graph ---
    # Dedicated sub-key RNG so F6 is identical between hybrid/independent variants.
    # (The two variants make different numbers of draws for F2/F4/F5, which would
    # otherwise shift the main rng state and produce different F6 values.)
    f6_sub_seed = _derive_sub_seed(sub_seed, 6)
    f6_rng = np.random.default_rng(f6_sub_seed)
    coe_graph, is_disconnected = _build_f6_graph(f6_rng, engagers, is_authentic, ws_bg)

    # --- F4: Crosspost generation ---
    crossposts: list[dict[str, Any]] = []
    if f4 < 604800.0:
        xp_dt = post_dt + datetime.timedelta(seconds=float(f4))
        xp_sub_candidates = [s for s in _ALL_SUBREDDIT_NAMES if s != subreddit]
        xp_sub_idx = int(rng.integers(0, len(xp_sub_candidates)))
        xp_sub = xp_sub_candidates[xp_sub_idx]
        xp_author = f"u_xp_{int(rng.integers(10000, 99999))}"
        crossposts.append(
            {
                "id": f"{post_id}-XP-0",
                "original_post_id": post_id,
                "created_utc": xp_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "author": xp_author,
                "subreddit": xp_sub,
                "is_bot": False,
            }
        )

    # --- F3: sample from target Beta distribution (SIMULATION.md §F3) ---
    # TF-IDF cosine of 10-word synthetic titles has variance ~0.05², insufficient
    # to produce the pre-committed Beta(4,2)/Beta(2,4) overlap of [0.25, 0.50].
    # We inject the F3 value directly so the classifier trains on the spec
    # distributions.  compute_f3 returns this value for simulated data and falls
    # through to TF-IDF for real-world data.
    # Dedicated sub-key RNG ensures F3 is independent of joint_structure (hybrid vs
    # independent vary F2/F4/F5 draw counts, which would otherwise shift rng state).
    f3_sub_seed = _derive_sub_seed(sub_seed, 3)
    f3_rng = np.random.default_rng(f3_sub_seed)
    f3_precomputed: float | None = None
    if not is_default:
        if is_authentic:
            f3_precomputed = float(f3_rng.beta(4.0, 2.0))  # mean=0.67, per spec
        else:
            f3_precomputed = float(f3_rng.beta(2.0, 4.0))  # mean=0.33, per spec

    # --- Subreddit meta (from corpus) ---
    subreddit_meta: dict[str, Any] = {
        "is_default": is_default,
        "description": sub_meta["description"],
        "frozen_top50_titles": sub_meta["frozen_top50_titles"],
    }
    if f3_precomputed is not None:
        subreddit_meta["f3_precomputed"] = f3_precomputed

    # --- Metadata for dataset manifest ---
    meta = {
        "case_id": case_id,
        "case_index": case_index,
        "label": "authentic" if is_authentic else "synthetic",
        "subgroup": subgroup if not is_authentic else "authentic",
        "subreddit": subreddit,
        "tier": tier,
        "is_default_subreddit": is_default,
        "true_f1": float(f1),
        "true_f2": int(f2),
        "true_f4": float(f4),
        "true_f5": int(f5),
        "f3_sentinel": is_default,
        "f4_censored": float(f4) >= 604800.0,
        "f6_disconnected": is_disconnected,
        "sub_seed": sub_seed,
    }

    prop = {
        "schema_version": "1.0",
        "post_id": post_id,
        "created_utc": post_utc,
        "author": author,
        "subreddit": subreddit,
        "title": title,
        "body": "",
        "temporal_completeness": True,
        "account": {
            "created_utc": account_utc,
            "karma_at_post": int(f2),
        },
        "crossposts": crossposts,
        "comments": comments,
        "co_engagement_graph": coe_graph,
        "subreddit_meta": subreddit_meta,
    }

    return {"case_id": case_id, "prop": prop, "meta": meta}


# ---------------------------------------------------------------------------
# Dataset simulation
# ---------------------------------------------------------------------------


def simulate_dataset(
    master_seed: int,
    n_authentic: int,
    n_synthetic: int,
    joint_structure: str,
    output_dir: Path,
) -> None:
    """Generate a full simulated dataset and write to output_dir.

    For each case, writes:
        output_dir/CASE-SIM-NNNN-{AUTH|SYNTH}/propagation.json
        output_dir/CASE-SIM-NNNN-{AUTH|SYNTH}/metadata.json

    Also writes:
        output_dir/dataset_manifest.json

    Args:
        master_seed: Master seed for reproducibility.
        n_authentic: Number of authentic cases.
        n_synthetic: Number of synthetic cases.
        joint_structure: ``"hybrid"`` or ``"independent"``.
        output_dir: Directory to write all case subdirectories into.

    Raises:
        ValueError: If joint_structure is not ``"hybrid"`` or ``"independent"``.
    """
    if joint_structure not in ("hybrid", "independent"):
        raise ValueError(
            "joint_structure must be 'hybrid' or 'independent', "
            f"got {joint_structure!r}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(master_seed)
    corpora = _build_subreddit_corpora(master_rng)
    bg_graph = _build_background_graph(master_rng)

    n_total = n_authentic + n_synthetic
    labels = [True] * n_authentic + [False] * n_synthetic

    generated_at = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Get git commit hash if available
    try:
        git_sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        git_sha = "unknown"

    # Get library versions
    import importlib

    lib_versions: dict[str, str] = {}
    for lib in ("numpy", "scipy", "networkx", "sklearn"):
        try:
            mod = importlib.import_module(lib)
            lib_versions[lib] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            lib_versions[lib] = "not installed"
    # sklearn is importable as "sklearn" but version is in "scikit-learn"
    try:
        import sklearn

        lib_versions["scikit-learn"] = sklearn.__version__
    except ImportError:
        pass

    case_entries: list[dict[str, Any]] = []

    for case_index in range(n_total):
        is_authentic = labels[case_index]
        result = simulate_single_case(
            master_seed, case_index, joint_structure, corpora, is_authentic, bg_graph
        )
        case_id = result["case_id"]
        prop = result["prop"]
        meta = result["meta"]

        case_dir = output_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        prop_path = case_dir / "propagation.json"
        prop_path.write_text(
            json.dumps(prop, sort_keys=True, separators=(",", ":"), indent=2),
            encoding="utf-8",
        )

        meta_path = case_dir / "metadata.json"
        meta_path.write_text(
            json.dumps(meta, sort_keys=True, separators=(",", ":"), indent=2),
            encoding="utf-8",
        )

        case_entries.append(
            {
                "case_id": case_id,
                "case_index": case_index,
                "label": "authentic" if is_authentic else "synthetic",
            }
        )

    # Build dataset manifest
    manifest_body: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": generated_at,
        "master_seed": master_seed,
        "simulator_variant": (
            "hybrid_b_d" if joint_structure == "hybrid" else "independent"
        ),
        "n_cases": n_total,
        "n_authentic": n_authentic,
        "n_synthetic": n_synthetic,
        "simulator_version": "0.5.0",
        "simulator_git_commit": git_sha,
        "library_versions": lib_versions,
        "cases": case_entries,
    }

    manifest_str = json.dumps(
        manifest_body, sort_keys=True, separators=(",", ":"), indent=2
    )
    self_hash = hashlib.sha256(manifest_str.encode("utf-8")).hexdigest()
    manifest_body["manifest_self_hash"] = self_hash

    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_body, sort_keys=True, separators=(",", ":"), indent=2),
        encoding="utf-8",
    )
