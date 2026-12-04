"""Tests of the label definition.

Synthetic tests run everywhere; tests on the real CORDIS data are skipped when the raw files
are not available (e.g. on a fresh clone without CORDIS_DATA_DIR).
"""

from __future__ import annotations

import pandas as pd
import pytest

from cordis.data import get_data_dir, parse_codes
from cordis.labels import build_code_index, build_labels, label_codes

# --- Synthetic vocabulary, mirroring the quirks of SciVocCodes.xlsx -------------------------
SCIVOC = pd.DataFrame(
    {
        "full_path": ["/med", "/med/basic", "/med/basic/virology", "/nat", "/nat/bio", "/nat/other", "/med/basic/x/"],
        "title": ["medical", "basic medicine", "virology", "natural", "biology", "other natural", "leaf without id"],
        "code": [21, 35, 155, 23, 49, None, None],
        "full_code": ["/21", "/21/35", "/21/35/155", "/23", "/23/49", "/23/", "/21/35/155/"],
    }
)


@pytest.fixture(scope="module")
def index():
    return build_code_index(SCIVOC)


def test_parse_codes():
    assert parse_codes("[155, 56306972, 325]") == [155, 56306972, 325]
    assert parse_codes(float("nan")) == []


def test_nan_codes_are_dropped_and_do_not_overwrite_parent(index):
    assert index.paths[155] == ("21", "35", "155")  # not clobbered by '/21/35/155/'
    assert "23/" not in index.names and index.names["21/35"] == "basic medicine"


def test_first_valid_code_rule_skips_level1_codes(index):
    lab = label_codes([23, 49, 155], index)  # 23 is level-1 only -> skipped
    assert lab["l2_code"] == "23/49" and lab["l1_code"] == "23"
    assert lab["l1_all"] == ["23", "21"]


def test_projects_without_valid_code_are_discarded():
    projects = pd.DataFrame({"projectID": [1, 2, 3], "codes": [[155], [], [21, 23]]})
    kept = build_labels(projects, SCIVOC, verbose=False)
    assert kept["projectID"].tolist() == [1]


def test_majority_tie_broken_by_first_appearance(index):
    lab = label_codes([155, 49, 35, 49], index)  # 21/35 twice, 23/49 twice -> first = 21/35
    assert lab["l2_majority"] == "21/35"
    lab = label_codes([49, 155, 35, 49], index)
    assert lab["l2_majority"] == "23/49"


# --- Real data ------------------------------------------------------------------------------
def _real_data_available() -> bool:
    try:
        get_data_dir()
        return True
    except FileNotFoundError:
        return False


real = pytest.mark.skipif(not _real_data_available(), reason="raw CORDIS files not available")


@pytest.fixture(scope="module")
def labelled():
    return build_labels(verbose=False)


@real
def test_ebola_project(labelled):
    row = labelled.set_index("projectID").loc[115843]
    assert list(row["codes"]) == [155, 56306972, 325, 137, 1609]
    assert row["l2_code"] == "21/35" and row["l2_name"] == "basic medicine"
    assert row["l1_code"] == "21"
    assert list(row["l2_all"]) == ["21/35", "21/33", "23/49"]
    # 21/33 and 23/49 appear twice each, 21/35 once -> tie -> first appearance = 21/33
    assert row["l2_majority"] != "21/35"
    assert row["l2_majority"] == "21/33"


@real
def test_real_counts(labelled):
    assert len(labelled) == 31_982  # 90.40 % of 35,378 (statement: ~90.31 %)
    assert labelled["l2_code"].nunique() == 39
    assert labelled["l1_code"].nunique() == 6
    assert (labelled["codes"].str.len() > 0).all()
