"""Constants, paths, and version information for CASCADE."""

import datetime
from pathlib import Path

VERSION: str = "0.9.1"
DEFAULT_SEED: int = 42
CASES_DIR: Path = Path("cases")
PAGE_SIZE: str = "A4"
AUDIT_FILENAME: str = "audit.jsonl"
MANIFEST_FILENAME: str = "manifest.json"
HASH_CHUNK_BYTES: int = 65536  # 64 KB chunks for memory-safe file hashing
TERMINAL_WIDTH: int = 80

# Phase 2 constants
MASTER_SEED: int = 20260502
SIMULATED_DATA_DIR: Path = Path("data/simulated")
# Models live inside the package so pip install bundles them automatically.
MODELS_DIR: Path = Path(__file__).parent / "models"
WINDOW_SECONDS: int = 3600  # F5 first-hour window
CROSSPOST_WINDOW_SECONDS: int = 604800  # F4 7-day window
F6_SENTINEL: float = 999.0
F4_SENTINEL: float = 604800.0
F3_SENTINEL: float = -1.0

# PDF /CreationDate determinism: project epoch + seed seconds.
# Two runs with identical seed produce identical /CreationDate bytes.
EPOCH_FOR_PDF_CREATIONDATE: datetime.datetime = datetime.datetime(
    2026, 1, 1, tzinfo=datetime.UTC
)
