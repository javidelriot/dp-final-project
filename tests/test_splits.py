"""Integrity checks of the committed split file."""

from __future__ import annotations

import pytest

from cordis.splits import SPLIT_PATH, load_split, make_split


@pytest.mark.skipif(not SPLIT_PATH.is_file(), reason="split file not created yet")
def test_split_is_disjoint_and_80_20():
    train, test = load_split()
    assert not set(train) & set(test)
    assert len(train) + len(test) == 31_982
    assert abs(len(test) / (len(train) + len(test)) - 0.2) < 0.001
    assert train == sorted(train) and test == sorted(test)


@pytest.mark.skipif(not SPLIT_PATH.is_file(), reason="split file not created yet")
def test_make_split_refuses_to_overwrite():
    with pytest.raises(FileExistsError):
        make_split(None, path=SPLIT_PATH)  # type: ignore[arg-type]
