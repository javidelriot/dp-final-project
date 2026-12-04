"""Reusable code for the CORDIS H2020 EuroSciVoc classification project."""

from pathlib import Path

#: Repository root (…/dp-final-project), resolved from this file's location.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = REPO_ROOT / "results"
DATA_DIR_LOCAL: Path = REPO_ROOT / "data"
