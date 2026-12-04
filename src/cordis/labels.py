"""Construction of the EuroSciVoc level-1 / level-2 labels.

Label definition (fixed by the assignment, see CLAUDE.md)
---------------------------------------------------------
Walk the project's codes **in the given order** and take the first one whose ``full_code``
has at least two segments. Its first two segments are the level-2 label (e.g. ``"21/35"``),
its first segment the level-1 label (``"21"``). Projects with no such code are discarded.

Extra columns for the ambiguity analysis
----------------------------------------
* ``l2_all`` / ``l1_all``: ordered, de-duplicated list of the level-2 / level-1 ancestors of
  *all* the project's codes.
* ``l2_majority`` / ``l1_majority``: the ancestor that occurs most often over the codes
  (one vote per code); ties are broken by first appearance.

Level-1 ancestors include codes that *are* level-1 nodes (e.g. code ``23`` = "natural
sciences"): a level-1 node is its own level-1 ancestor, so it does count as evidence for that
field. Level-2 ancestors only exist for codes with ≥ 2 segments, consistently with the
level-2 label rule.

Data-cleaning decisions on ``SciVocCodes.xlsx`` (logged at run time)
-------------------------------------------------------------------
* 3 rows have ``code = NaN`` and a ``full_code`` with a trailing ``/`` (e.g. ``/27/79/483/``):
  the node's own id is missing and the last non-empty segment is its *parent's* id. These
  rows are **dropped**: a project cannot reference a node without an id, and keeping them
  (e.g. by filling the code from the last segment) would create duplicate keys that
  overwrite the real parent node. One of them is ``/23/`` "other natural sciences", a
  level-2 area that therefore can never appear as a label.
* Duplicated ``code`` values are checked for; if any exist the **first** row wins and a
  warning is emitted. (In the distributed file, after dropping the NaN rows, there are none.)
* Segments are split on ``/`` with empty strings removed, so trailing slashes never create
  fake empty segments.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

LABEL_COLUMNS = ["l2_code", "l2_name", "l1_code", "l1_name", "l2_all", "l1_all", "l2_majority", "l1_majority"]


@dataclass(frozen=True)
class CodeIndex:
    """Lookup tables derived from ``SciVocCodes.xlsx``.

    ``paths`` maps a numeric code to its tuple of path segments, e.g. ``155 -> ("21", "35", "155")``.
    ``names`` maps a path prefix (``"21"`` or ``"21/35"``) to its title.
    """

    paths: dict[int, tuple[str, ...]]
    names: dict[str, str]


def split_full_code(full_code: str) -> tuple[str, ...]:
    """Split ``"/21/35/155"`` into ``("21", "35", "155")``, ignoring empty segments."""
    return tuple(s for s in str(full_code).split("/") if s)


def build_code_index(scivoc: pd.DataFrame) -> CodeIndex:
    """Clean the SciVoc table (see module docstring) and build the lookup tables."""
    nan_rows = scivoc[scivoc["code"].isna()]
    for _, row in nan_rows.iterrows():
        logger.info("SciVoc: dropping row with code=NaN: full_code=%r title=%r", row["full_code"], row["title"])
    clean = scivoc.dropna(subset=["code"]).copy()
    clean["code"] = clean["code"].astype(int)

    dup_mask = clean["code"].duplicated(keep="first")
    if dup_mask.any():
        for code in clean.loc[dup_mask, "code"].unique():
            logger.warning("SciVoc: code %d is duplicated; keeping its first row", code)
        clean = clean[~dup_mask]
    else:
        logger.info("SciVoc: no duplicated codes after dropping the %d NaN-code rows", len(nan_rows))

    paths = {int(c): split_full_code(fc) for c, fc in zip(clean["code"], clean["full_code"])}
    for code, segs in paths.items():
        if not segs or segs[-1] != str(code):
            logger.warning("SciVoc: code %d does not match the last segment of its path %s", code, segs)

    # Names of level-1 and level-2 nodes, keyed by "21" / "21/35".
    names: dict[str, str] = {}
    for title, fc in zip(scivoc["title"], scivoc["full_code"]):
        segs = split_full_code(fc)
        if 1 <= len(segs) <= 2 and not str(fc).endswith("/"):
            names["/".join(segs)] = str(title)
    return CodeIndex(paths=paths, names=names)


def _first_most_common(seq: Sequence[str]) -> str | None:
    """Most frequent element of ``seq``; ties broken by first appearance. ``None`` if empty."""
    if not seq:
        return None
    counts = Counter(seq)
    best = max(counts.values())
    return next(x for x in seq if counts[x] == best)


def _dedupe(seq: Sequence[str]) -> list[str]:
    """Distinct elements of ``seq`` in order of first appearance."""
    return list(dict.fromkeys(seq))


def label_codes(codes: Sequence[int], index: CodeIndex) -> dict[str, object]:
    """Compute all label columns for one project's ordered list of codes.

    Returns ``l2_code = None`` when no code has ≥ 2 segments (the project must be discarded).
    """
    paths = [index.paths[c] for c in codes if c in index.paths]
    l2_seq = ["/".join(p[:2]) for p in paths if len(p) >= 2]
    l1_seq = [p[0] for p in paths]

    l2_code = l2_seq[0] if l2_seq else None
    l1_code = l2_code.split("/")[0] if l2_code else None
    return {
        "l2_code": l2_code,
        "l2_name": index.names.get(l2_code) if l2_code else None,
        "l1_code": l1_code,
        "l1_name": index.names.get(l1_code) if l1_code else None,
        "l2_all": _dedupe(l2_seq),
        "l1_all": _dedupe(l1_seq),
        "l2_majority": _first_most_common(l2_seq),
        "l1_majority": _first_most_common(l1_seq),
    }


def build_labels(
    projects: pd.DataFrame | None = None,
    scivoc: pd.DataFrame | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Add the label columns to the projects table and drop projects without a valid label.

    ``projects`` must have a ``codes`` column (``list[int]``), as returned by
    :func:`cordis.data.load_projects`; both arguments default to loading the raw files.
    """
    if projects is None or scivoc is None:
        from cordis.data import load_projects, load_scivoc

        projects = load_projects() if projects is None else projects
        scivoc = load_scivoc() if scivoc is None else scivoc

    index = build_code_index(scivoc)
    unknown = {c for codes in projects["codes"] for c in codes if c not in index.paths}
    if unknown:
        logger.warning("%d distinct project codes are not in SciVoc and are ignored: %s", len(unknown), sorted(unknown)[:20])

    labels = pd.DataFrame([label_codes(c, index) for c in projects["codes"]], index=projects.index)
    out = pd.concat([projects.drop(columns=LABEL_COLUMNS, errors="ignore"), labels], axis=1)

    n_total = len(out)
    kept = out[out["l2_code"].notna()].reset_index(drop=True)
    if verbose:
        n_no_codes = int((projects["codes"].str.len() == 0).sum())
        print(
            f"Labels: kept {len(kept):,} / {n_total:,} projects ({100 * len(kept) / n_total:.2f} %); "
            f"discarded {n_total - len(kept):,} ({n_no_codes:,} without codes, "
            f"{n_total - len(kept) - n_no_codes:,} with only level-1 codes). "
            f"{kept['l2_code'].nunique()} level-2 classes, {kept['l1_code'].nunique()} level-1 classes."
        )
    return kept


def label_vocabulary(labelled: pd.DataFrame, scivoc: pd.DataFrame) -> pd.DataFrame:
    """Table of every level-1 and level-2 node with its number of projects as primary label.

    Nodes that never occur as a label are kept with ``count = 0`` so the table also documents
    which vocabulary areas are absent from the data.
    """
    index = build_code_index(scivoc)
    counts = pd.concat([labelled["l1_code"].value_counts(), labelled["l2_code"].value_counts()])
    rows = [
        {"code": code, "name": name, "level": code.count("/") + 1, "count": int(counts.get(code, 0))}
        for code, name in index.names.items()
    ]
    vocab = pd.DataFrame(rows).sort_values(["level", "count"], ascending=[True, False], ignore_index=True)
    return vocab
