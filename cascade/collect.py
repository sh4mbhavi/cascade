"""cascade collect: automatically fetch Reddit propagation data from a post URL.

No API credentials are required.  Uses Reddit's public JSON API with a
7-second inter-request delay to stay safely under the unauthenticated rate
limit (~10 req/min).

Collected data is written to ``cases/<case-id>/input/propagation.json`` in the
schema expected by ``cascade analyse``.  A media file can be copied in at the
same time via the ``--media`` flag.

Limitation: ``account.karma_at_post`` records the poster's *current* total
karma, not the value at the moment of posting.  For posts less than a week old
the difference is negligible; for older posts it may drift.  This is flagged in
``collection_meta.karma_is_current_not_at_post`` inside the JSON.
"""

from __future__ import annotations

import json
import re
import shutil
import ssl
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any, TypedDict

from rich.console import Console

from cascade.config import TERMINAL_WIDTH, VERSION

console = Console()

_CONFIG_DIR = Path(__file__).parent.parent / "config"
_UA = "cascade-collect/0.9 (github.com/sh4mbhavi/cascade; forensic research tool)"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _load_known_bots() -> frozenset[str]:
    """Load known crosspost bot usernames from config/known_crosspost_bots.json.

    Returns:
        Frozenset of bot usernames, empty if the file is not present.
    """
    bot_path = _CONFIG_DIR / "known_crosspost_bots.json"
    if bot_path.exists():
        raw: dict[str, Any] = json.loads(bot_path.read_text(encoding="utf-8"))
        return frozenset(str(b["username"]) for b in raw.get("bots", []))
    return frozenset()


_KNOWN_BOT_NAMES: frozenset[str] = _load_known_bots()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _rule(text: str) -> str:
    return text + "─" * max(0, TERMINAL_WIDTH - len(text))


def _utc_str(ts: float) -> str:
    """Convert a Unix timestamp to an ISO 8601 UTC string ending in Z.

    Args:
        ts: Unix timestamp (seconds since epoch).

    Returns:
        String like ``"2024-11-16T08:54:08Z"``.
    """
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_utc() -> str:
    """Return the current UTC time as an ISO 8601 string ending in Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _comment_status(author: str, body: str) -> str:
    """Infer a comment's status from Reddit API author and body fields.

    Args:
        author: The comment's ``author`` field from the Reddit API.
        body: The comment's ``body`` field from the Reddit API.

    Returns:
        One of ``"active"``, ``"deleted"``, or ``"removed"``.
    """
    if author == "[deleted]":
        return "deleted"
    if body in ("[removed]", "[deleted]"):
        return "removed"
    return "active"


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------


def parse_reddit_url(url: str) -> tuple[str, str]:
    """Parse a Reddit post URL and return (subreddit, post_id).

    Supports standard Reddit post URLs:
        ``https://www.reddit.com/r/{subreddit}/comments/{post_id}/...``
        ``https://reddit.com/r/{subreddit}/comments/{post_id}/...``

    Args:
        url: Reddit post URL string.

    Returns:
        Tuple of ``(subreddit, post_id)``.

    Raises:
        ValueError: If the URL does not match the expected Reddit pattern.
    """
    pattern = r"reddit\.com/r/([^/?#]+)/comments/([a-z0-9]+)"
    m = re.search(pattern, url, re.IGNORECASE)
    if not m:
        raise ValueError(
            f"Cannot parse Reddit URL: {url!r}\n"
            "Expected: https://www.reddit.com/r/<subreddit>/comments/<id>/..."
        )
    return m.group(1), m.group(2)


# ---------------------------------------------------------------------------
# HTTP client with rate limiting
# ---------------------------------------------------------------------------


class _Fetcher:
    """Reddit public JSON API client with automatic inter-request rate limiting.

    Reddit allows approximately 10 unauthenticated requests per minute.
    This client enforces a 7-second gap between calls to stay well within
    that budget.
    """

    _DELAY: float = 7.0

    def __init__(self) -> None:
        self._last: float = 0.0
        self._ctx: ssl.SSLContext = ssl.create_default_context()

    def get(self, url: str) -> Any:
        """Fetch ``url`` and return the parsed JSON body.

        Waits up to ``_DELAY`` seconds since the previous call before
        making the request.

        Args:
            url: Full URL to fetch (must return JSON).

        Returns:
            Parsed JSON (dict, list, or scalar).

        Raises:
            urllib.error.HTTPError: On HTTP 4xx / 5xx responses.
            urllib.error.URLError: On connection errors.
        """
        elapsed = time.monotonic() - self._last
        if elapsed < self._DELAY:
            time.sleep(self._DELAY - elapsed)

        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, context=self._ctx, timeout=15) as resp:
            data: Any = json.loads(resp.read())
        self._last = time.monotonic()
        return data


# ---------------------------------------------------------------------------
# TypedDict for results
# ---------------------------------------------------------------------------


class CollectResult(TypedDict):
    """Output returned by :func:`run_collect`."""

    propagation_path: str
    media_path: str
    post_id: str
    subreddit: str
    num_comments_collected: int
    num_crossposts_collected: int
    karma_is_approximate: bool


# ---------------------------------------------------------------------------
# Main collection pipeline
# ---------------------------------------------------------------------------


def run_collect(
    case_dir: Path,
    case_id: str,
    url: str,
    media_src: Path | None = None,
) -> CollectResult:
    """Fetch Reddit propagation data for a post and write propagation.json.

    Makes up to ~12 API calls to Reddit's public JSON endpoints. No
    credentials are required.  Call order:

    1. Post thread (post metadata + comments in one call)
    2. Posting account ``/about.json``
    3. Subreddit ``/about.json``
    4. Subreddit top posts (reference corpus for F3)
    5. Post duplicates / crossposts (only if ``num_crossposts > 0``)
    6. Comment history for each of the first 3 engagers (co-engagement graph)

    Args:
        case_dir: Path to the case directory.  Created if absent.
        case_id: Case identifier string (used for display and metadata).
        url: Standard Reddit post URL.
        media_src: Optional path to the media file to copy into
            ``cases/<case-id>/input/media.png``.  If ``None``, no file is
            copied and the user must add one before running ``cascade analyse``.

    Returns:
        :class:`CollectResult` with paths and summary metadata.

    Raises:
        ValueError: If ``url`` cannot be parsed as a Reddit post URL.
        FileNotFoundError: If ``media_src`` is given but does not exist.
        urllib.error.HTTPError: If the Reddit API returns a 4xx/5xx error.
    """
    console.print(_rule("─── CASCADE COLLECT "))
    console.print(f"[#E8A0BF][*][/#E8A0BF] URL:           [dim]{url}[/dim]")
    console.print(f"[#E8A0BF][*][/#E8A0BF] Case ID:       [dim]{case_id}[/dim]")
    console.print()

    subreddit, post_id = parse_reddit_url(url)
    fetcher = _Fetcher()

    # ------------------------------------------------------------------
    # Step 1 — post metadata + comments
    # ------------------------------------------------------------------
    console.print("[#E8A0BF][*][/#E8A0BF] Fetching:      post metadata and comments...")
    try:
        thread: Any = fetcher.get(
            f"https://www.reddit.com/r/{subreddit}/comments/{post_id}.json?limit=200"
        )
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise urllib.error.HTTPError(
                url,
                404,
                f"Post not found: r/{subreddit}/comments/{post_id}",
                exc.hdrs,
                exc.fp,
            ) from exc
        raise

    post_data: dict[str, Any] = thread[0]["data"]["children"][0]["data"]
    raw_comments: list[Any] = thread[1]["data"]["children"]

    title = str(post_data.get("title", ""))
    body = str(post_data.get("selftext", "") or "")
    post_author = str(post_data.get("author", ""))
    post_created_ts = float(post_data.get("created_utc", 0))
    num_crossposts_reported = int(post_data.get("num_crossposts", 0))
    post_created_utc = _utc_str(post_created_ts)

    console.print(
        f'[green][+][/green] Post:          [dim]"{title[:60]}"'
        f" (r/{subreddit})[/dim]"
    )

    # Parse comments list
    comments: list[dict[str, Any]] = []
    for child in raw_comments:
        if child.get("kind") != "t1":
            continue
        cd: dict[str, Any] = child.get("data", {})
        c_author = str(cd.get("author", ""))
        c_body = str(cd.get("body", "") or "")
        c_ts = float(cd.get("created_utc", post_created_ts))
        comments.append(
            {
                "id": str(cd.get("id", "")),
                "author": c_author,
                "created_utc": _utc_str(c_ts),
                "status": _comment_status(c_author, c_body),
            }
        )

    console.print(
        f"[green][+][/green] Comments:      [dim]{len(comments)} collected[/dim]"
    )

    # ------------------------------------------------------------------
    # Step 2 — posting account info
    # ------------------------------------------------------------------
    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Fetching:      account info for u/{post_author}..."
    )
    acct_created_utc = ""
    karma_at_post = 0
    karma_is_approximate = True

    try:
        acct_data: Any = fetcher.get(
            f"https://www.reddit.com/user/{post_author}/about.json"
        )
        ad: dict[str, Any] = acct_data.get("data", {})
        acct_ts = float(ad.get("created_utc", 0))
        acct_created_utc = _utc_str(acct_ts)
        karma_at_post = int(ad.get("total_karma", 0))
        age_days = (post_created_ts - acct_ts) / 86400.0
        console.print(
            f"[green][+][/green] Account:       [dim]age {age_days:.0f}d"
            f" | karma {karma_at_post:,} (current)[/dim]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(
            f"[yellow][!] Account fetch failed ({exc}) — fields will be empty[/yellow]"
        )

    # ------------------------------------------------------------------
    # Step 3 — subreddit metadata
    # ------------------------------------------------------------------
    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Fetching:      subreddit metadata for r/{subreddit}..."
    )
    sub_description = ""
    is_default = False

    try:
        sub_about: Any = fetcher.get(f"https://www.reddit.com/r/{subreddit}/about.json")
        sd: dict[str, Any] = sub_about.get("data", {})
        sub_description = str(
            sd.get("description", "") or sd.get("public_description", "") or ""
        )
        sub_type = str(sd.get("subreddit_type", "public"))
        subscribers = int(sd.get("subscribers", 0))
        console.print(
            f"[green][+][/green] Subreddit:     [dim]{sub_type},"
            f" {subscribers:,} subscribers[/dim]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow][!] Subreddit fetch failed ({exc})[/yellow]")

    # ------------------------------------------------------------------
    # Step 4 — top posts for F3 reference corpus
    # ------------------------------------------------------------------
    console.print(
        f"[#E8A0BF][*][/#E8A0BF] Fetching:      top posts from r/{subreddit} (F3 corpus)..."
    )
    frozen_top50_titles: list[str] = []

    try:
        top_data: Any = fetcher.get(
            f"https://www.reddit.com/r/{subreddit}/top.json?limit=50&t=month"
        )
        for child in top_data.get("data", {}).get("children", []):
            t = str(child.get("data", {}).get("title", "")).strip()
            if t:
                frozen_top50_titles.append(t)
        console.print(
            f"[green][+][/green] Ref corpus:    [dim]{len(frozen_top50_titles)} titles[/dim]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow][!] Top posts fetch failed ({exc})[/yellow]")

    # ------------------------------------------------------------------
    # Step 5 — crossposts (only if any were reported)
    # ------------------------------------------------------------------
    crossposts: list[dict[str, Any]] = []

    if num_crossposts_reported > 0:
        console.print(
            f"[#E8A0BF][*][/#E8A0BF] Fetching:      crossposts"
            f" ({num_crossposts_reported} reported)..."
        )
        try:
            dup_data: Any = fetcher.get(
                f"https://www.reddit.com/r/{subreddit}/duplicates/{post_id}.json?limit=25"
            )
            for child in dup_data[1]["data"]["children"]:
                if child.get("kind") != "t3":
                    continue
                xd: dict[str, Any] = child.get("data", {})
                xp_author = str(xd.get("author", ""))
                xp_ts = float(xd.get("created_utc", post_created_ts))
                crossposts.append(
                    {
                        "id": str(xd.get("id", "")),
                        "author": xp_author,
                        "subreddit": str(xd.get("subreddit", "")),
                        "created_utc": _utc_str(xp_ts),
                        "is_bot": xp_author in _KNOWN_BOT_NAMES,
                    }
                )
            console.print(
                f"[green][+][/green] Crossposts:    [dim]{len(crossposts)} retrieved[/dim]"
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow][!] Crosspost fetch failed ({exc})[/yellow]")
    else:
        console.print("[#E8A0BF][*][/#E8A0BF] Crossposts:    [dim]none reported[/dim]")

    # ------------------------------------------------------------------
    # Step 6 — co-engagement graph
    # ------------------------------------------------------------------
    console.print(
        "[#E8A0BF][*][/#E8A0BF] Building:      co-engagement graph"
        " (up to 3 API calls)..."
    )

    window_start_ts = post_created_ts - (90 * 86400)

    distinct_engagers: list[str] = []
    for c in comments:
        a = c["author"]
        if a not in (post_author, "[deleted]") and a not in distinct_engagers:
            distinct_engagers.append(a)
        if len(distinct_engagers) == 3:
            break

    coe_nodes: list[str] = list(distinct_engagers)
    coe_edges: list[list[str]] = []

    if len(distinct_engagers) >= 2:
        thread_ids: dict[str, set[str]] = {}
        for username in distinct_engagers:
            try:
                hist: Any = fetcher.get(
                    f"https://www.reddit.com/user/{username}/comments.json?limit=100"
                )
                ids: set[str] = set()
                for child in hist.get("data", {}).get("children", []):
                    cd2: dict[str, Any] = child.get("data", {})
                    if float(cd2.get("created_utc", 0)) >= window_start_ts:
                        link_id = str(cd2.get("link_id", ""))
                        if link_id:
                            ids.add(link_id)
                thread_ids[username] = ids
            except Exception:  # noqa: BLE001
                thread_ids[username] = set()

        for u1, u2 in combinations(distinct_engagers, 2):
            if thread_ids.get(u1, set()) & thread_ids.get(u2, set()):
                coe_edges.append([u1, u2])

    console.print(
        f"[green][+][/green] Graph:         [dim]{len(coe_nodes)} nodes,"
        f" {len(coe_edges)} edges[/dim]"
    )

    # ------------------------------------------------------------------
    # Step 7 — assemble propagation.json
    # ------------------------------------------------------------------
    propagation: dict[str, Any] = {
        "schema_version": "1.0",
        "post_id": post_id,
        "author": post_author,
        "subreddit": subreddit,
        "created_utc": post_created_utc,
        "title": title,
        "body": body,
        "temporal_completeness": True,
        "account": {
            "created_utc": acct_created_utc,
            "karma_at_post": karma_at_post,
        },
        "subreddit_meta": {
            "is_default": is_default,
            "description": sub_description,
            "frozen_top50_titles": frozen_top50_titles,
        },
        "comments": comments,
        "crossposts": crossposts,
        "co_engagement_graph": {
            "nodes": coe_nodes,
            "edges": coe_edges,
        },
        "collection_meta": {
            "karma_is_current_not_at_post": karma_is_approximate,
            "source_url": url,
            "collected_at": _now_utc(),
            "cascade_version": VERSION,
        },
    }

    # ------------------------------------------------------------------
    # Step 8 — write files
    # ------------------------------------------------------------------
    input_dir = case_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    prop_path = input_dir / "propagation.json"
    prop_path.write_text(
        json.dumps(propagation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    console.print(f"[green][+][/green] Written:       [dim]{prop_path}[/dim]")

    media_dest = input_dir / "media.png"
    if media_src is not None:
        if not media_src.exists():
            raise FileNotFoundError(f"Media file not found: {media_src}")
        shutil.copy2(media_src, media_dest)
        console.print(
            f"[green][+][/green] Media:         [dim]{media_src}"
            f" → input/media.png[/dim]"
        )
    else:
        console.print(
            "[yellow][!][/yellow] No media file provided."
            f" Add your file at:\n    [dim]{media_dest}[/dim]"
        )

    console.print()
    console.print(_rule("─── COLLECTION COMPLETE "))
    if karma_is_approximate:
        console.print(
            "[yellow][!][/yellow] [bold]karma_at_post[/bold] is the poster's current karma"
            " — not the value at posting time."
            " For recent posts this is negligible; for older posts it may differ."
        )
    console.print(
        f"[green][+][/green] Next step:  "
        f"[#E8A0BF]cascade analyse --case {case_id} --seed 42[/#E8A0BF]"
    )
    console.print()

    return CollectResult(
        propagation_path=str(prop_path),
        media_path=str(media_dest) if media_src is not None else "",
        post_id=post_id,
        subreddit=subreddit,
        num_comments_collected=len(comments),
        num_crossposts_collected=len(crossposts),
        karma_is_approximate=karma_is_approximate,
    )
