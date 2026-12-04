"""Build the labels, save the label vocabulary and create a fixed split (run once per version).

Usage:  python scripts/make_split.py [--version 2] [--force]

Outputs: results/phase0/label_vocabulary.csv, data/splits/split_v<version>.json (committed),
results/phase0/split_comparison.json. Without --force an existing split file is never
overwritten. Afterwards prints diagnostics comparing every split file present.
"""

from __future__ import annotations

import argparse
import json
import logging

from cordis import RESULTS_DIR
from cordis.data import load_projects, load_scivoc
from cordis.labels import build_labels, label_vocabulary
from cordis.splits import (
    CURRENT_VERSION,
    SPLIT_PATHS,
    crossing_groups,
    load_split,
    make_split,
    max_proportion_gap,
    split_class_counts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=CURRENT_VERSION, choices=sorted(SPLIT_PATHS))
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    scivoc = load_scivoc()
    labelled = build_labels(load_projects(), scivoc)

    out_dir = RESULTS_DIR / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)
    label_vocabulary(labelled, scivoc).to_csv(out_dir / "label_vocabulary.csv", index=False)

    if args.force or not SPLIT_PATHS[args.version].exists():
        make_split(labelled, version=args.version, force=args.force)
    else:
        print(f"{SPLIT_PATHS[args.version]} exists; not regenerated (use --force).")

    comparison = {}
    for version, path in SPLIT_PATHS.items():
        if not path.exists():
            continue
        train, test = load_split(path)
        counts = split_class_counts(labelled, train, test)
        comparison[f"v{version}"] = {
            "n_train": len(train),
            "n_test": len(test),
            "test_fraction": round(len(test) / (len(train) + len(test)), 4),
            "duplicate_groups_crossing": crossing_groups(labelled, train, test),
            "max_abs_class_proportion_gap": round(max_proportion_gap(labelled, train, test), 5),
            "smallest_classes": counts.head(5).reset_index().to_dict(orient="records"),
        }
        c = comparison[f"v{version}"]
        print(f"\n=== split v{version}: {c['n_train']:,} / {c['n_test']:,} (test {c['test_fraction']:.4f}); "
              f"duplicate groups crossing = {c['duplicate_groups_crossing']}; "
              f"max |p_train - p_test| = {c['max_abs_class_proportion_gap']:.5f}")
        print(counts.head(5).to_string())
    (out_dir / "split_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    main()
