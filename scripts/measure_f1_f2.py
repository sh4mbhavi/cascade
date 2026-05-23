"""F1↔F2 Arctic Shift measurement (OPEN_QUESTIONS §2 / SIMULATION.md L86–105).

Methodology (ratified 2026-05-02, sub-decisions ratified 2026-05-08):
  - Population: unique submitters with submissions in the last 90 days.
  - Sample size target: 5 000 unique authors.
  - Variables: ``account_age_days`` (from creation timestamp), ``current_karma``
    (point-in-time karma not preserved by Arctic Shift; current is the available
    signal — documented limitation).
  - Filters (locked): drop suspended/deleted authors, ``karma <= 0``,
    ``account_age_days < 1``.
  - Model: log-linear OLS, ``log(karma) ~ alpha + beta * log(age_days)``.
  - Output: ``cases/F1F2-MEASUREMENT/`` with raw CSV, scatter plot, methodology
    report (β, α, R², residual SE, sample stats), and ``measurement_metadata.json``
    sufficient to reproduce the regression from the CSV.

Auth modes:
  - ``unauth`` (default) — hits ``https://www.reddit.com/user/<name>/about.json``
    directly with a descriptive User-Agent. Reddit caps unauth at ~10 req/min
    per IP; we throttle to one request every ``--throttle-secs`` seconds
    (default 7) to stay safely below. Backs off on 429. ~9.5 h for 5 000.
  - ``praw`` — uses PRAW with OAuth credentials (REDDIT_CLIENT_ID etc.). ~50 min
    for 5 000. Requires an approved Reddit app (currently gated through
    ``developers.reddit.com/app-registration`` review).

Survivorship-bias preempt: the regression is fit on accounts that posted
recently — the population CASCADE actually scores. Survivorship-corrected
estimates of the F1↔F2 relationship across the full Reddit population are out
of scope.

Reddit current karma is not reproducible across runs. The Arctic Shift sample
is reproducible by ``--seed`` and the captured window timestamps; the karma
fetch is timestamped and recorded but will drift if the script is re-run later.
The CSV is the canonical artefact.

Usage (default — unauthenticated):
    python scripts/measure_f1_f2.py --target-n 200    # ~24 min pilot
    python scripts/measure_f1_f2.py --target-n 5000   # ~9.5 h overnight

Usage (PRAW, when API access is approved):
    export REDDIT_CLIENT_ID=...
    export REDDIT_CLIENT_SECRET=...
    export REDDIT_USERNAME=...
    python scripts/measure_f1_f2.py --auth-mode praw --target-n 5000

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit
    these propagation patterns at the rate the simulation assumes. Real-world
    validation is explicit future work.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ARCTIC_SHIFT_BASE = "https://arctic-shift.photon-reddit.com/api/posts/search"
REDDIT_ABOUT_BASE = "https://www.reddit.com/user/{name}/about.json"
USER_AGENT_ARCTIC = "cascade-research/0.9 (https://github.com/sh4mbhavi/cascade)"
USER_AGENT_REDDIT = (
    "cascade-research/0.9 (academic; https://github.com/sh4mbhavi/cascade)"
)
OUTPUT_DIR = Path("cases/F1F2-MEASUREMENT")
SAMPLE_PAGE_SIZE = 100  # Arctic Shift max per request
DEFAULT_SEED = 20260508
DEFAULT_TARGET_N = 5000
DEFAULT_WINDOW_DAYS = 90
DEFAULT_THROTTLE_SECS = 7.0  # 8.5 req/min — under unauth 10/min IP cap
DEFAULT_AUTH_MODE = "unauth"
ARCTIC_SHIFT_RETRIES = 3
ARCTIC_SHIFT_BACKOFF_SECS = 2.0
UNAUTH_429_BACKOFF_SECS = 60.0  # If we hit 429, sleep this long
UNAUTH_MAX_RETRIES_PER_AUTHOR = 2


@dataclass
class AuthorRecord:
    """One row of the regression input."""

    author: str
    fetched_at: int  # unix UTC of the PRAW lookup
    status: str  # "ok" | "suspended" | "deleted" | "not_found" | "praw_error"
    created_utc: float | None
    total_karma: int | None
    account_age_days: float | None


def _http_get_json(url: str) -> dict[str, Any]:
    """GET JSON with simple retry/backoff; returns parsed dict."""
    last_err: Exception | None = None
    for attempt in range(ARCTIC_SHIFT_RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT_ARCTIC})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = resp.read().decode("utf-8")
            parsed: dict[str, Any] = json.loads(payload)
            return parsed
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last_err = exc
            time.sleep(ARCTIC_SHIFT_BACKOFF_SECS * (attempt + 1))
    raise RuntimeError(f"Arctic Shift GET failed after retries: {url} :: {last_err!r}")


def sample_unique_authors(
    *,
    target_n: int,
    window_days: int,
    seed: int,
    now_utc: int,
) -> tuple[list[str], dict[str, Any]]:
    """Walk the Arctic Shift `posts/search` endpoint backwards in time.

    Strategy: walk by ``before`` timestamp (the API returns posts *before* the
    given epoch, descending). Step back through the window in pages of
    SAMPLE_PAGE_SIZE; collect unique authors until we hit ``target_n``.

    Returns ``(authors, query_metadata)``. ``authors`` is the raw deduplicated
    order-of-encounter list (truncated to target_n); ``query_metadata`` records
    every API call for reproducibility audit.
    """
    rng = random.Random(seed)  # used only for stable pool ordering, see end
    window_start = now_utc - window_days * 86400
    seen: dict[str, int] = {}  # author -> first-seen created_utc
    cursor = now_utc
    pages: list[dict[str, Any]] = []
    page_num = 0
    empty_pages = 0

    print(
        f"[sample] window: {window_start} → {now_utc} "
        f"(last {window_days}d); target unique authors: {target_n}",
        flush=True,
    )

    while len(seen) < target_n and cursor > window_start:
        page_num += 1
        params = {
            "limit": str(SAMPLE_PAGE_SIZE),
            "before": str(cursor),
            "after": str(window_start),
            "fields": "author,created_utc,subreddit,id",
        }
        url = f"{ARCTIC_SHIFT_BASE}?{urllib.parse.urlencode(params)}"
        page_start = time.time()
        body = _http_get_json(url)
        page_elapsed = time.time() - page_start
        rows = body.get("data", [])
        if not rows:
            empty_pages += 1
            if empty_pages >= 3:
                print(
                    f"[sample] three consecutive empty pages at cursor={cursor}; "
                    f"stopping early at {len(seen)} unique authors.",
                    flush=True,
                )
                break
            cursor -= 86400  # step back a day and try again
            continue
        empty_pages = 0
        oldest_in_page = cursor
        for row in rows:
            author = row.get("author")
            ts = row.get("created_utc")
            if not author or author == "[deleted]" or ts is None:
                continue
            if author not in seen:
                seen[author] = int(ts)
            if isinstance(ts, int | float) and ts < oldest_in_page:
                oldest_in_page = int(ts)
        # Advance cursor one second past the oldest seen in this page.
        new_cursor = max(window_start, oldest_in_page - 1)
        pages.append(
            {
                "page": page_num,
                "cursor_before": cursor,
                "rows": len(rows),
                "unique_total": len(seen),
                "elapsed_s": round(page_elapsed, 3),
            }
        )
        if page_num % 10 == 0:
            print(
                f"[sample] page {page_num}: rows={len(rows)} "
                f"unique={len(seen)} cursor={cursor}",
                flush=True,
            )
        if new_cursor >= cursor:
            cursor -= 1  # safety: never stall
        else:
            cursor = new_cursor

    authors = list(seen.keys())
    # Stable shuffle for downstream reproducibility, then truncate.
    rng.shuffle(authors)
    authors = authors[:target_n]
    metadata = {
        "window_start_utc": window_start,
        "window_end_utc": now_utc,
        "window_days": window_days,
        "target_n": target_n,
        "unique_authors_collected": len(seen),
        "authors_returned": len(authors),
        "page_count": page_num,
        "seed": seed,
    }
    return authors, metadata


def fetch_authors_via_praw(
    authors: list[str],
    *,
    client_id: str,
    client_secret: str,
    username: str,
) -> list[AuthorRecord]:
    """Look up each author via PRAW; return AuthorRecords with karma + age.

    Uses read-only OAuth (script app + no password = anonymous-but-authed,
    ~600 req/min). For each redditor we record:
      - is_suspended → status=suspended
      - PRAW NotFound  → status=not_found  (deleted account)
      - other PRAW errors → status=praw_error
      - otherwise: status=ok with created_utc + total_karma + age
    """
    try:
        import praw
        import prawcore
    except ImportError as exc:
        raise RuntimeError(
            "praw is not installed. `pip install praw==7.7.1` then re-run."
        ) from exc

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=f"cascade-research:0.9 (by /u/{username})",
    )
    reddit.read_only = True

    out: list[AuthorRecord] = []
    n = len(authors)
    print(f"[praw] fetching {n} authors via PRAW (read-only OAuth)…", flush=True)
    t0 = time.time()
    for i, name in enumerate(authors, start=1):
        ts = int(time.time())
        try:
            r = reddit.redditor(name)
            # Force load
            try:
                created_utc = float(r.created_utc)
                total_karma = int(getattr(r, "total_karma", 0) or 0)
                if total_karma == 0:
                    # Some accounts don't expose total_karma; fall back.
                    link_k = int(getattr(r, "link_karma", 0) or 0)
                    comment_k = int(getattr(r, "comment_karma", 0) or 0)
                    total_karma = link_k + comment_k
                if getattr(r, "is_suspended", False):
                    out.append(AuthorRecord(name, ts, "suspended", None, None, None))
                    continue
                age_days = (ts - created_utc) / 86400.0
                out.append(
                    AuthorRecord(name, ts, "ok", created_utc, total_karma, age_days)
                )
            except prawcore.exceptions.NotFound:
                out.append(AuthorRecord(name, ts, "not_found", None, None, None))
            except AttributeError:
                # Suspended redditors raise AttributeError on most fields
                out.append(AuthorRecord(name, ts, "suspended", None, None, None))
        except prawcore.exceptions.NotFound:
            out.append(AuthorRecord(name, ts, "not_found", None, None, None))
        except prawcore.exceptions.RequestException as exc:
            out.append(AuthorRecord(name, ts, "praw_error", None, None, None))
            print(f"[praw]   {name}: request error {exc!r}", flush=True)
        except Exception as exc:  # noqa: BLE001 — record & continue
            out.append(AuthorRecord(name, ts, "praw_error", None, None, None))
            print(f"[praw]   {name}: {type(exc).__name__}: {exc}", flush=True)
        if i % 100 == 0 or i == n:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            print(
                f"[praw] {i}/{n}  ({rate:.1f}/s, {elapsed:.0f}s elapsed)",
                flush=True,
            )
    return out


def fetch_authors_via_unauth(
    authors: list[str],
    *,
    throttle_secs: float,
    user_agent: str = USER_AGENT_REDDIT,
) -> list[AuthorRecord]:
    """Look up each author via the public ``/user/<name>/about.json`` endpoint.

    Reddit's unauth limit is ~10 req/min per IP; ``throttle_secs=7`` keeps us
    safely below. On HTTP 429 we back off for ``UNAUTH_429_BACKOFF_SECS`` and
    retry up to ``UNAUTH_MAX_RETRIES_PER_AUTHOR`` times. Other HTTP errors are
    recorded and we continue.

    Suspended accounts return ``{"is_suspended": true}`` (different shape — no
    karma fields). Deleted accounts return 404. Both treated as filterable.
    """
    out: list[AuthorRecord] = []
    n = len(authors)
    print(
        f"[unauth] fetching {n} authors via /about.json "
        f"(throttle: {throttle_secs}s, ETA: {n * throttle_secs / 60:.0f} min)…",
        flush=True,
    )
    t0 = time.time()
    for i, name in enumerate(authors, start=1):
        ts = int(time.time())
        url = REDDIT_ABOUT_BASE.format(name=urllib.parse.quote(name, safe=""))
        record: AuthorRecord | None = None
        for attempt in range(UNAUTH_MAX_RETRIES_PER_AUTHOR + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": user_agent, "Accept": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = resp.read().decode("utf-8")
                payload = json.loads(body)
                data = payload.get("data") or {}
                if data.get("is_suspended"):
                    record = AuthorRecord(name, ts, "suspended", None, None, None)
                    break
                created_utc = data.get("created_utc")
                if created_utc is None:
                    record = AuthorRecord(name, ts, "praw_error", None, None, None)
                    break
                total_karma = data.get("total_karma")
                if total_karma is None:
                    total_karma = (data.get("link_karma") or 0) + (
                        data.get("comment_karma") or 0
                    )
                age_days = (ts - float(created_utc)) / 86400.0
                record = AuthorRecord(
                    name, ts, "ok", float(created_utc), int(total_karma), age_days
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    record = AuthorRecord(name, ts, "not_found", None, None, None)
                    break
                if exc.code in (403, 451):
                    # 403 sometimes = suspended; 451 = legal hold
                    record = AuthorRecord(name, ts, "suspended", None, None, None)
                    break
                if exc.code == 429:
                    print(
                        f"[unauth]   {name}: 429; sleeping {UNAUTH_429_BACKOFF_SECS}s "
                        f"(attempt {attempt + 1}/{UNAUTH_MAX_RETRIES_PER_AUTHOR + 1})",
                        flush=True,
                    )
                    time.sleep(UNAUTH_429_BACKOFF_SECS)
                    continue
                # 5xx or other transient — retry
                if 500 <= exc.code < 600 and attempt < UNAUTH_MAX_RETRIES_PER_AUTHOR:
                    time.sleep(throttle_secs * 2)
                    continue
                record = AuthorRecord(name, ts, "praw_error", None, None, None)
                print(f"[unauth]   {name}: HTTP {exc.code}", flush=True)
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt < UNAUTH_MAX_RETRIES_PER_AUTHOR:
                    time.sleep(throttle_secs * 2)
                    continue
                record = AuthorRecord(name, ts, "praw_error", None, None, None)
                print(f"[unauth]   {name}: {type(exc).__name__}: {exc}", flush=True)
                break
        if record is None:
            record = AuthorRecord(name, ts, "praw_error", None, None, None)
        out.append(record)
        # Throttle between successful requests.
        time.sleep(throttle_secs)
        if i % 20 == 0 or i == n:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            eta_remaining = (n - i) * throttle_secs
            print(
                f"[unauth] {i}/{n}  ({rate:.2f}/s, {elapsed:.0f}s elapsed, "
                f"ETA {eta_remaining / 60:.0f} min)",
                flush=True,
            )
    return out


def apply_filters(
    records: list[AuthorRecord],
) -> tuple[list[AuthorRecord], dict[str, int]]:
    """Apply the locked filters; return (kept, skip_counts)."""
    counts = {
        "total": len(records),
        "suspended_or_deleted": 0,
        "praw_error": 0,
        "karma_le_zero": 0,
        "age_lt_one_day": 0,
        "kept": 0,
    }
    kept: list[AuthorRecord] = []
    for r in records:
        if r.status in ("suspended", "not_found", "deleted"):
            counts["suspended_or_deleted"] += 1
            continue
        if r.status == "praw_error":
            counts["praw_error"] += 1
            continue
        if r.total_karma is None or r.total_karma <= 0:
            counts["karma_le_zero"] += 1
            continue
        if r.account_age_days is None or r.account_age_days < 1.0:
            counts["age_lt_one_day"] += 1
            continue
        kept.append(r)
    counts["kept"] = len(kept)
    return kept, counts


def fit_loglinear(records: list[AuthorRecord]) -> dict[str, float]:
    """OLS on log(karma) ~ alpha + beta · log(age_days). Returns coefficients."""
    if not records:
        raise RuntimeError("No records survived filtering — cannot fit regression.")
    x = np.array(
        [np.log(r.account_age_days) for r in records if r.account_age_days],
        dtype=np.float64,
    )
    y = np.array(
        [np.log(r.total_karma) for r in records if r.total_karma],
        dtype=np.float64,
    )
    res = stats.linregress(x, y)
    n = len(records)
    # residual SE = sqrt( SSR / (n-2) ); SSR = (1 - R²) · sum((y - y_bar)²)
    ss_total = float(np.sum((y - y.mean()) ** 2))
    ssr = (1.0 - float(res.rvalue) ** 2) * ss_total
    residual_se = float(np.sqrt(ssr / max(1, n - 2)))
    return {
        "alpha": float(res.intercept),
        "beta": float(res.slope),
        "r_squared": float(res.rvalue) ** 2,
        "residual_se": residual_se,
        "beta_stderr": float(res.stderr),
        "alpha_stderr": float(res.intercept_stderr),
        "p_value_beta": float(res.pvalue),
        "n": n,
        "log_age_mean": float(x.mean()),
        "log_age_std": float(x.std(ddof=1)),
        "log_karma_mean": float(y.mean()),
        "log_karma_std": float(y.std(ddof=1)),
    }


def write_artefacts(
    *,
    output_dir: Path,
    args: argparse.Namespace,
    sample_metadata: dict[str, Any],
    records: list[AuthorRecord],
    skip_counts: dict[str, int],
    fit: dict[str, float],
    started_at: str,
    finished_at: str,
) -> dict[str, str]:
    """Write CSV, scatter plot, JSON metadata, and Markdown report. Returns hashes."""
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "f1f2_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "author",
                "fetched_at_utc",
                "status",
                "created_utc",
                "total_karma",
                "account_age_days",
            ]
        )
        for r in records:  # full record set incl. filtered-out, for transparency
            writer.writerow(
                [
                    r.author,
                    r.fetched_at,
                    r.status,
                    r.created_utc if r.created_utc is not None else "",
                    r.total_karma if r.total_karma is not None else "",
                    f"{r.account_age_days:.6f}"
                    if r.account_age_days is not None
                    else "",
                ]
            )

    # Scatter plot uses kept records only.
    kept = [
        r
        for r in records
        if r.status == "ok"
        and r.total_karma
        and r.total_karma > 0
        and r.account_age_days
        and r.account_age_days >= 1.0
    ]
    plot_path = output_dir / "f1f2_scatter.png"
    if kept:
        x = np.array([np.log(r.account_age_days) for r in kept])  # type: ignore[arg-type]
        y = np.array([np.log(r.total_karma) for r in kept])  # type: ignore[arg-type]
        fig, ax = plt.subplots(figsize=(7, 5), dpi=120)
        ax.scatter(x, y, s=6, alpha=0.35, color="#3a7ca5")
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            xs,
            fit["alpha"] + fit["beta"] * xs,
            color="#c1272d",
            linewidth=1.5,
            label=(
                f"OLS: log(karma) = {fit['alpha']:.3f} + {fit['beta']:.3f} · log(age)\n"
                f"R²={fit['r_squared']:.3f}, n={fit['n']}"
            ),
        )
        ax.set_xlabel("log(account_age_days)")
        ax.set_ylabel("log(total_karma)")
        ax.set_title("F1↔F2 measurement: Reddit submitter karma vs. account age")
        ax.legend(loc="upper left", fontsize=9, frameon=False)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)

    # Reproducibility metadata.
    meta = {
        "script": "scripts/measure_f1_f2.py",
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "sample": sample_metadata,
        "skip_counts": skip_counts,
        "fit": fit,
        "filters_applied": [
            "drop suspended/deleted",
            "drop karma <= 0",
            "drop account_age_days < 1.0",
        ],
        "limitations": [
            "Reddit current karma is point-in-time at fetch; not the karma at "
            "post time. Documented limitation per OPEN_QUESTIONS §2.",
            "Sample population is recently-active submitters in the last "
            f"{args.window_days} days. Survivorship-corrected estimates are "
            "out of scope.",
        ],
    }
    json_path = output_dir / "measurement_metadata.json"
    json_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    # Markdown report.
    placeholder_beta = 1.4
    delta_beta = fit["beta"] - placeholder_beta
    in_sensitivity = abs(delta_beta) <= 0.3  # SIMULATION.md L103 sensitivity range
    sensitivity_note = (
        f"Within published-placeholder sensitivity range "
        f"(|Δβ| ≤ 0.3): {in_sensitivity}."
    )
    report_lines = [
        "# F1↔F2 measurement report",
        "",
        f"_Generated by `scripts/measure_f1_f2.py` on {finished_at} (UTC)._",
        "",
        "## Methodology",
        "",
        "- Population: unique Reddit submitters with at least one submission in "
        f"the last {args.window_days} days (Arctic Shift `/api/posts/search`, "
        "walked backwards by `before` cursor).",
        f"- Sample size target: {args.target_n} unique authors. "
        f"Achieved: **{len(records)}** fetched / "
        f"**{skip_counts['kept']}** kept after filters.",
        (
            "- Author lookup: PRAW read-only OAuth (`reddit.redditor(name)`)."
            if args.auth_mode == "praw"
            else f"- Author lookup: unauthenticated `GET /user/<name>/about.json` "
            f"with descriptive User-Agent and {args.throttle_secs}s throttle "
            "(under the 10 req/min IP cap)."
        ),
        "- Filters (locked, ratified 2026-05-08): drop suspended/deleted, "
        "drop `total_karma ≤ 0`, drop `account_age_days < 1`.",
        "- Model: OLS, `log(total_karma) = α + β · log(account_age_days)`.",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **β (slope)** | **{fit['beta']:.4f}** |",
        f"| α (intercept) | {fit['alpha']:.4f} |",
        f"| R² | {fit['r_squared']:.4f} |",
        f"| Residual SE | {fit['residual_se']:.4f} |",
        f"| β stderr | {fit['beta_stderr']:.4f} |",
        f"| α stderr | {fit['alpha_stderr']:.4f} |",
        f"| p-value (β) | {fit['p_value_beta']:.3e} |",
        f"| n (kept) | {fit['n']} |",
        "",
        "### Sample funnel",
        "",
        "| Stage | Count |",
        "|---|---|",
        f"| Authors fetched | {skip_counts['total']} |",
        f"| Suspended / deleted / not-found | {skip_counts['suspended_or_deleted']} |",
        f"| PRAW errors | {skip_counts['praw_error']} |",
        f"| Karma ≤ 0 | {skip_counts['karma_le_zero']} |",
        f"| Account age < 1 day | {skip_counts['age_lt_one_day']} |",
        f"| **Kept (regression input)** | **{skip_counts['kept']}** |",
        "",
        "## Substitution against placeholder",
        "",
        f"- Placeholder β (v0.5.0-rc1): **{placeholder_beta}**",
        f"- Measured β: **{fit['beta']:.4f}**",
        f"- Δβ = measured − placeholder = **{delta_beta:+.4f}**",
        f"- {sensitivity_note}",
        "",
        "## Survivorship-bias preempt",
        "",
        "The F1↔F2 correlation is measured on the population of recently-active "
        "submitters, which is the population CASCADE actually scores. "
        "Survivorship-corrected estimates of the F1↔F2 relationship across the "
        "entire Reddit user-base are out of scope.",
        "",
        "## Reproducibility notes",
        "",
        "- Arctic Shift queries are deterministic for a fixed window "
        "(window timestamps captured in `measurement_metadata.json`).",
        "- Author shuffle is seeded via `--seed`.",
        "- Reddit current-karma values are point-in-time; re-running this script "
        "later will not produce byte-identical CSV outputs. The CSV is the "
        "canonical regression input; re-fit from CSV if exact reproduction is "
        "required.",
        "",
        "## Simulated-data caveat (verbatim, CLAUDE.md §6)",
        "",
        "> Results on simulated data demonstrate that the CASCADE methodology is "
        "sound in principle. They do not demonstrate that real-world deepfakes "
        "exhibit these propagation patterns at the rate the simulation assumes. "
        "Real-world validation is explicit future work.",
        "",
    ]
    report_path = output_dir / "measurement_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    # Hash all artefacts for the manifest.
    hashes: dict[str, str] = {}
    for path in (csv_path, plot_path, json_path, report_path):
        if path.exists():
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[path.name] = h
    return hashes


def main() -> int:
    """CLI entry point. Parse args, sample, fetch, fit, and write artefacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-n", type=int, default=DEFAULT_TARGET_N)
    parser.add_argument("--window-days", type=int, default=DEFAULT_WINDOW_DAYS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--auth-mode",
        choices=("unauth", "praw"),
        default=DEFAULT_AUTH_MODE,
        help="`unauth` = public /about.json (default; no creds); `praw` = OAuth.",
    )
    parser.add_argument(
        "--throttle-secs",
        type=float,
        default=DEFAULT_THROTTLE_SECS,
        help="Seconds between unauth requests (default 7 → 8.5 req/min).",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Sample authors only; skip the karma fetch (smoke test).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Override output directory (default: cases/F1F2-MEASUREMENT).",
    )
    args = parser.parse_args()

    started_at = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
    now_utc = int(_dt.datetime.now(_dt.UTC).timestamp())

    print(
        f"[main] target_n={args.target_n} "
        f"window_days={args.window_days} seed={args.seed}"
    )
    authors, sample_meta = sample_unique_authors(
        target_n=args.target_n,
        window_days=args.window_days,
        seed=args.seed,
        now_utc=now_utc,
    )
    print(f"[main] sampled {len(authors)} unique authors from Arctic Shift.")

    if args.skip_fetch:
        # Smoke test path: write the author list and exit.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "authors_only.txt").write_text(
            "\n".join(authors), encoding="utf-8"
        )
        print(f"[main] --skip-fetch: wrote author list to {args.output_dir}.")
        return 0

    if args.auth_mode == "praw":
        client_id = os.environ.get("REDDIT_CLIENT_ID")
        client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
        username = os.environ.get("REDDIT_USERNAME")
        if not (client_id and client_secret and username):
            print(
                "ERROR: --auth-mode=praw requires REDDIT_CLIENT_ID, "
                "REDDIT_CLIENT_SECRET, REDDIT_USERNAME env vars.",
                file=sys.stderr,
            )
            return 2
        records = fetch_authors_via_praw(
            authors,
            client_id=client_id,
            client_secret=client_secret,
            username=username,
        )
    else:
        records = fetch_authors_via_unauth(authors, throttle_secs=args.throttle_secs)
    kept, counts = apply_filters(records)
    print(f"[main] kept {len(kept)} / {len(records)} after filters: {counts}")
    fit = fit_loglinear(kept)
    finished_at = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
    hashes = write_artefacts(
        output_dir=args.output_dir,
        args=args,
        sample_metadata=sample_meta,
        records=records,
        skip_counts=counts,
        fit=fit,
        started_at=started_at,
        finished_at=finished_at,
    )
    print("\n=== F1↔F2 measurement complete ===")
    print(f"  β (slope)     = {fit['beta']:.4f}")
    print(f"  α (intercept) = {fit['alpha']:.4f}")
    print(f"  R²            = {fit['r_squared']:.4f}")
    print(f"  residual SE   = {fit['residual_se']:.4f}")
    print(f"  n             = {fit['n']}")
    print(f"  output dir    = {args.output_dir}")
    for name, sha in hashes.items():
        print(f"    {name}  sha256={sha[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
