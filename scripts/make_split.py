"""Build the labels, save the label vocabulary and create the fixed split (run once).

Usage:  python scripts/make_split.py [--force]

Outputs: results/phase0/label_vocabulary.csv, data/splits/split_v1.json (committed).
Without --force an existing split file is never overwritten.
"""

from __future__ import annotations

import argparse
import logging

from cordis import RESULTS_DIR
from cordis.data import load_projects, load_scivoc
from cordis.labels import build_labels, label_vocabulary
from cordis.splits import make_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    scivoc = load_scivoc()
    labelled = build_labels(load_projects(), scivoc)

    out_dir = RESULTS_DIR / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)
    label_vocabulary(labelled, scivoc).to_csv(out_dir / "label_vocabulary.csv", index=False)
    print(f"Saved {out_dir / 'label_vocabulary.csv'}")

    make_split(labelled, force=args.force)


if __name__ == "__main__":
    main()
