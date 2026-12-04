"""The fixed train+validation / test split used by every experiment.

Two versions exist; **v2 is the one in use** (``load_split()`` / ``apply_split()`` default to it).

* ``split_v1.json`` — stratified 80/20 on ``l2_code``, ``random_state=42`` (``train_test_split``).
  Kept only for traceability: 8 groups of identical abstracts straddled it (leakage).
* ``split_v2.json`` — stratified on ``l2_code`` **and grouped by identical abstract**: every set
  of projects with the same (normalized) summary lies entirely in train or entirely in test.
  Built with ``StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)``; the first
  fold is the test set (≈ 20 %). See docs/DATA_LOG.md, entry D08.

Non-obvious choices
-------------------
* Group key = SHA-1 of the summary after collapsing whitespace, stripping and lower-casing.
  Normalizing beyond ``.strip()`` catches 3 more duplicate groups (texts differing only in
  spacing or case), which leak just the same. A cryptographic hash is used instead of Python's
  ``hash()`` because the latter is salted per process (PYTHONHASHSEED): the group order, and
  hence the shuffled folds, would change from run to run.
* The labelled table is **sorted by projectID before splitting**, so the split depends only on
  the set of projects and the seed, not on file or cache row order.
* IDs are stored **sorted** in the JSON (deterministic, diff-friendly).
* Level 1 uses the very same ID split (level 1 is a function of level 2).
* :func:`make_split` refuses to overwrite an existing file unless ``force=True``: regenerating
  a split silently would invalidate every earlier result.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from cordis import DATA_DIR_LOCAL

SPLIT_DIR = DATA_DIR_LOCAL / "splits"
SPLIT_PATHS = {1: SPLIT_DIR / "split_v1.json", 2: SPLIT_DIR / "split_v2.json"}
CURRENT_VERSION = 2
SPLIT_PATH = SPLIT_PATHS[CURRENT_VERSION]
SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5  # v2: 1 / N_SPLITS = TEST_SIZE
STRATIFY = "l2_code"
GROUPING = "identical summary (whitespace-collapsed, stripped, lower-cased)"


def normalize_summary(text: str) -> str:
    """Normalization used to decide that two abstracts are identical."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def summary_group_ids(summaries: pd.Series) -> np.ndarray:
    """Deterministic group id per project: SHA-1 of the normalized summary."""
    return summaries.map(lambda s: hashlib.sha1(normalize_summary(s).encode("utf-8")).hexdigest()).to_numpy()


def make_split(
    labelled: pd.DataFrame,
    version: int = CURRENT_VERSION,
    path: Path | None = None,
    force: bool = False,
    verbose: bool = True,
) -> tuple[list[int], list[int]]:
    """Create and save split ``version`` (1 or 2) of ``labelled`` (output of ``build_labels``).

    Raises ``FileExistsError`` if the target file exists and ``force`` is False.
    """
    path = Path(path) if path is not None else SPLIT_PATHS[version]
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass force=True to overwrite it deliberately.")

    df = labelled.sort_values("projectID").reset_index(drop=True)
    ids, y = df["projectID"].to_numpy(), df[STRATIFY].to_numpy()
    if version == 1:
        train_ids, test_ids = train_test_split(ids, test_size=TEST_SIZE, stratify=y, random_state=SEED)
        extra: dict[str, object] = {}
    elif version == 2:
        groups = summary_group_ids(df["summary"])
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        train_idx, test_idx = next(cv.split(ids, y, groups))
        train_ids, test_ids = ids[train_idx], ids[test_idx]
        extra = {"grouping": GROUPING, "method": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
                                                 f"random_state={SEED}), first fold = test"}
    else:
        raise ValueError(f"Unknown split version {version}")

    train, test = sorted(int(i) for i in train_ids), sorted(int(i) for i in test_ids)
    payload = {
        "version": version,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "stratify": STRATIFY,
        **extra,
        "n_train": len(train),
        "n_test": len(test),
        "sklearn_version": sklearn.__version__,
        "train": train,
        "test": test,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")

    if verbose:
        print(f"Split v{version} saved to {path}: {len(train):,} train+validation / {len(test):,} test "
              f"(test fraction {len(test) / (len(train) + len(test)):.4f})")
    return train, test


def load_split(path: Path = SPLIT_PATH) -> tuple[list[int], list[int]]:
    """Return ``(train_ids, test_ids)`` from a saved split file (default: the current version, v2)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; create it once with scripts/make_split.py")
    payload = json.loads(path.read_text())
    return payload["train"], payload["test"]


def apply_split(labelled: pd.DataFrame, path: Path = SPLIT_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``labelled`` into ``(train_df, test_df)`` according to a saved split (default v2).

    Fails if the split and the table do not contain exactly the same projects (which would
    mean the label definition or the data changed since the split was made).
    """
    train_ids, test_ids = load_split(path)
    split_ids = set(train_ids) | set(test_ids)
    table_ids = set(labelled["projectID"])
    if split_ids != table_ids:
        raise ValueError(
            f"Split/table mismatch: {len(split_ids - table_ids)} split IDs not in table, "
            f"{len(table_ids - split_ids)} table IDs not in split."
        )
    is_test = labelled["projectID"].isin(set(test_ids))
    return labelled[~is_test].reset_index(drop=True), labelled[is_test].reset_index(drop=True)


# --- Diagnostics ------------------------------------------------------------------------------
def split_class_counts(labelled: pd.DataFrame, train_ids: list[int], test_ids: list[int]) -> pd.DataFrame:
    """Per-class counts in train and test, smallest classes first."""
    lab = labelled.set_index("projectID")[STRATIFY]
    counts = pd.DataFrame(
        {"train": lab.loc[train_ids].value_counts(), "test": lab.loc[test_ids].value_counts()}
    ).fillna(0).astype(int)
    counts["total"] = counts["train"] + counts["test"]
    counts["test_frac"] = (counts["test"] / counts["total"]).round(3)
    return counts.sort_values("total")


def max_proportion_gap(labelled: pd.DataFrame, train_ids: list[int], test_ids: list[int]) -> float:
    """Largest absolute difference between a class's share of train and its share of test."""
    lab = labelled.set_index("projectID")[STRATIFY]
    p_train = lab.loc[train_ids].value_counts(normalize=True)
    p_test = lab.loc[test_ids].value_counts(normalize=True)
    return float(p_train.sub(p_test, fill_value=0).abs().max())


def crossing_groups(labelled: pd.DataFrame, train_ids: list[int], test_ids: list[int]) -> int:
    """Number of duplicate-abstract groups that have members in both train and test."""
    g = pd.Series(summary_group_ids(labelled["summary"]), index=labelled["projectID"])
    return len(set(g.loc[train_ids]) & set(g.loc[test_ids]))
