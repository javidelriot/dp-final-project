"""The single fixed train+validation / test split used by every experiment.

Stratified on the level-2 label, 80 / 20, ``random_state=42``, stored as project IDs in
``data/splits/split_v1.json`` (committed). Every experiment loads it with :func:`load_split`
or :func:`apply_split`; nothing else in the project may draw a test set.

Non-obvious choices
-------------------
* The labelled table is **sorted by projectID before splitting**, so the split depends only on
  the set of projects and the seed, not on the row order of the xlsx file or of the cache.
* IDs are stored **sorted** in the JSON, which makes the file deterministic and diff-friendly.
* The level-1 split is the same ID split (level 1 is a deterministic function of level 2), so
  the level-1 experiment uses the very same test projects.
* :func:`make_split` refuses to overwrite an existing file unless ``force=True``: regenerating
  the split silently would invalidate every earlier result.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from cordis import DATA_DIR_LOCAL

SPLIT_PATH = DATA_DIR_LOCAL / "splits" / "split_v1.json"
SEED = 42
TEST_SIZE = 0.2
STRATIFY = "l2_code"


def make_split(
    labelled: pd.DataFrame,
    path: Path = SPLIT_PATH,
    force: bool = False,
    verbose: bool = True,
) -> tuple[list[int], list[int]]:
    """Create and save the stratified 80/20 split of ``labelled`` (output of ``build_labels``).

    Raises ``FileExistsError`` if ``path`` exists and ``force`` is False.
    """
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass force=True to overwrite it deliberately.")

    df = labelled.sort_values("projectID")
    train_ids, test_ids = train_test_split(
        df["projectID"].to_numpy(),
        test_size=TEST_SIZE,
        stratify=df[STRATIFY].to_numpy(),
        random_state=SEED,
    )
    train, test = sorted(int(i) for i in train_ids), sorted(int(i) for i in test_ids)

    payload = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "stratify": STRATIFY,
        "n_train": len(train),
        "n_test": len(test),
        "sklearn_version": sklearn.__version__,
        "train": train,
        "test": test,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")

    if verbose:
        print(f"Split saved to {path}: {len(train):,} train+validation / {len(test):,} test")
        print(split_class_counts(labelled, train, test).head(5).to_string())
    return train, test


def load_split(path: Path = SPLIT_PATH) -> tuple[list[int], list[int]]:
    """Return ``(train_ids, test_ids)`` from the saved split file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; create it once with scripts/make_split.py")
    payload = json.loads(path.read_text())
    return payload["train"], payload["test"]


def apply_split(labelled: pd.DataFrame, path: Path = SPLIT_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``labelled`` into ``(train_df, test_df)`` according to the saved split.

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


def split_class_counts(labelled: pd.DataFrame, train_ids: list[int], test_ids: list[int]) -> pd.DataFrame:
    """Per-class counts in train and test, smallest classes first."""
    lab = labelled.set_index("projectID")[STRATIFY]
    counts = pd.DataFrame(
        {"train": lab.loc[train_ids].value_counts(), "test": lab.loc[test_ids].value_counts()}
    ).fillna(0).astype(int)
    counts["total"] = counts["train"] + counts["test"]
    counts["test_frac"] = (counts["test"] / counts["total"]).round(3)
    return counts.sort_values("total")
