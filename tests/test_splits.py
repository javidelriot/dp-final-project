"""Integrity checks of the committed split files."""

from __future__ import annotations

import pytest

from cordis.splits import SPLIT_PATH, SPLIT_PATHS, load_split, make_split, normalize_summary, summary_group_ids

needs_split = pytest.mark.skipif(not SPLIT_PATH.is_file(), reason="split file not created yet")


def test_current_split_is_v2():
    assert SPLIT_PATH == SPLIT_PATHS[2]


def test_group_ids_are_deterministic_and_normalized():
    import pandas as pd

    ids = summary_group_ids(pd.Series(["A  text\n", "a text", "other"]))
    assert ids[0] == ids[1] != ids[2]
    assert len(ids[2]) == 40  # SHA-1 hex digest, not Python's per-process salted hash()
    assert (summary_group_ids(pd.Series(["other"])) == ids[2]).all()
    assert normalize_summary("  Foo\tBAR ") == "foo bar"


@needs_split
@pytest.mark.parametrize("version", sorted(SPLIT_PATHS))
def test_split_is_disjoint_and_80_20(version):
    train, test = load_split(SPLIT_PATHS[version])
    assert not set(train) & set(test)
    assert len(train) + len(test) == 31_982
    assert abs(len(test) / (len(train) + len(test)) - 0.2) < 0.005
    assert train == sorted(train) and test == sorted(test)


@needs_split
def test_make_split_refuses_to_overwrite():
    with pytest.raises(FileExistsError):
        make_split(None, path=SPLIT_PATH)  # type: ignore[arg-type]


@needs_split
def test_no_summary_in_both_train_and_test():
    from cordis.data import get_data_dir
    from cordis.labels import build_labels

    try:
        get_data_dir()
    except FileNotFoundError:
        pytest.skip("raw CORDIS files not available")
    labelled = build_labels(verbose=False).set_index("projectID")
    train, test = load_split()
    train_texts = set(labelled.loc[train, "summary"].map(normalize_summary))
    test_texts = set(labelled.loc[test, "summary"].map(normalize_summary))
    assert not train_texts & test_texts
