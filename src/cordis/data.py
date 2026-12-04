"""Loading of the raw CORDIS H2020 files.

The raw ``.xlsx`` files are never committed. Their folder is read from the environment
variable ``CORDIS_DATA_DIR`` (absolute, or relative to the repository root) and defaults
to ``../H2020`` relative to the repository root.

Reading ``projects.xlsx`` (35 MB) takes ~30 s, so the parsed table is cached as parquet
in the git-ignored ``data/cache/`` folder. The cache is rebuilt automatically when the
source file is newer than the cache.
"""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path

import pandas as pd

from cordis import DATA_DIR_LOCAL, REPO_ROOT

logger = logging.getLogger(__name__)

PROJECTS_FILE = "projects.xlsx"
SCIVOC_FILE = "SciVocCodes.xlsx"
CACHE_DIR = DATA_DIR_LOCAL / "cache"
PROJECTS_CACHE = CACHE_DIR / "projects.parquet"


def get_data_dir() -> Path:
    """Return the folder holding the raw xlsx files.

    Uses ``CORDIS_DATA_DIR`` if set (relative paths are resolved against the repo root),
    otherwise ``<repo>/../H2020``. Raises ``FileNotFoundError`` with a helpful message if
    the folder or the expected files are missing.
    """
    raw = os.environ.get("CORDIS_DATA_DIR", "../H2020")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    missing = [f for f in (PROJECTS_FILE, SCIVOC_FILE) if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"CORDIS data folder '{path}' is missing {missing}. Set the environment variable "
            "CORDIS_DATA_DIR to the folder containing projects.xlsx and SciVocCodes.xlsx "
            "(see .env.example)."
        )
    return path


def parse_codes(value: object) -> list[int]:
    """Parse one ``euroSciVocCode`` cell (a string such as ``"[155, 325]"``) into ``list[int]``.

    NaN / empty cells become ``[]``. ``ast.literal_eval`` is used instead of ``eval`` because
    it only accepts Python literals and therefore cannot execute code.
    """
    if not isinstance(value, str) or not value.strip():
        return []
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"Unexpected euroSciVocCode value: {value!r}")
    return [int(c) for c in parsed]


def load_raw_projects() -> pd.DataFrame:
    """Read ``projects.xlsx`` exactly as distributed (no parsing, no cache)."""
    return pd.read_excel(get_data_dir() / PROJECTS_FILE)


def load_projects(use_cache: bool = True) -> pd.DataFrame:
    """Load the projects table with an extra ``codes`` column (``list[int]``, ``[]`` if NaN).

    All 19 original columns are kept untouched; ``codes`` is the parsed ``euroSciVocCode``.
    """
    src = get_data_dir() / PROJECTS_FILE
    if use_cache and PROJECTS_CACHE.is_file() and PROJECTS_CACHE.stat().st_mtime >= src.stat().st_mtime:
        df = pd.read_parquet(PROJECTS_CACHE)
        df["codes"] = df["codes"].apply(lambda a: [int(c) for c in a])
        return df

    logger.info("Reading %s (this takes a while; result will be cached)", src)
    df = pd.read_excel(src)
    df["codes"] = df["euroSciVocCode"].apply(parse_codes)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(PROJECTS_CACHE, index=False)
        logger.info("Cached parsed projects to %s", PROJECTS_CACHE)
    return df


def load_scivoc() -> pd.DataFrame:
    """Read ``SciVocCodes.xlsx`` as distributed (columns ``full_path``, ``title``, ``code``, ``full_code``).

    Cleaning (NaN codes, duplicates) is done explicitly in :func:`cordis.labels.build_code_index`
    so that every decision is logged in one place.
    """
    return pd.read_excel(get_data_dir() / SCIVOC_FILE)
