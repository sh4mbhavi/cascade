"""Create a minimal dummy case for testing the Phase 1 pipeline.

Usage:
    python scripts/make_dummy_case.py [CASE_ID]

Creates cases/<CASE_ID>/input/media.png and propagation.json if they do
not already exist. Safe to re-run; does not overwrite existing files.
"""
from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path


def _make_minimal_png() -> bytes:
    """Return bytes for a valid 1x1 white RGB PNG without external dependencies."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        length = struct.pack(">I", len(data))
        crc = struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return length + tag + data + crc

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    # 1x1 RGB: filter byte 0 + R=255, G=255, B=255
    idat = chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    iend = chunk(b"IEND", b"")
    return signature + ihdr + idat + iend


def _make_propagation_json() -> str:
    """Return a minimal propagation metadata JSON string."""
    data = {
        "post_id": "dummy001",
        "author": "testuser",
        "subreddit": "test",
        "created_utc": 1745000000,
        "title": "Dummy post for CASCADE Phase 1 testing",
        "crossposts": [],
        "comments": [],
        "reposts": [],
    }
    return json.dumps(data, indent=2) + "\n"


def make_dummy_case(case_id: str) -> None:
    """Create minimal dummy case input files under cases/<case_id>/input/.

    Args:
        case_id: Case identifier string.
    """
    input_dir = Path("cases") / case_id / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    media = input_dir / "media.png"
    if not media.exists():
        media.write_bytes(_make_minimal_png())
        print(f"Created: {media}")
    else:
        print(f"Exists:  {media}")

    prop = input_dir / "propagation.json"
    if not prop.exists():
        prop.write_text(_make_propagation_json(), encoding="utf-8")
        print(f"Created: {prop}")
    else:
        print(f"Exists:  {prop}")


if __name__ == "__main__":
    cid = sys.argv[1] if len(sys.argv) > 1 else "TEST-DUMMY-20260501-000000"
    make_dummy_case(cid)
