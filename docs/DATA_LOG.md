# Data operations log

Chronological record of every operation that modifies, filters, splits, transforms or represents
the data, from the raw `.xlsx` files to the input of each model, so the pipeline can be understood
without reading the code. Entries are **append-only**: a later decision that replaces an earlier one
gets a new entry referring to it; old entries are never rewritten.

## Pipeline at a glance

| # | Phase | Operation | Rows in → out | Classes (L2 / L1) | Code |
|---|---|---|---|---|---|
| D01 | 0 | Load `projects.xlsx`, parse `euroSciVocCode` into `codes` | 35,378 → 35,378 | – | `data.py::load_projects` |
| D02 | 0 | Clean `SciVocCodes.xlsx`: drop 3 code-less rows; check duplicates (none) | 1,013 → 1,010 vocabulary rows | – | `labels.py::build_code_index` |
| D03 | 0 | Level-2 / level-1 labels by the first-valid-code rule | 35,378 → 35,378 | 39 / 6 | `labels.py::label_codes` |
| D04 | 0 | Discard projects without a valid level-2 code | 35,378 → 31,982 (90.40 %) | 39 / 6 | `labels.py::build_labels` |
| D05 | 0 | Auxiliary columns `l2_all`, `l1_all`, `l2_majority`, `l1_majority` | 31,982 → 31,982 | 39 / 6 | `labels.py::label_codes` |
| D06 | 0 | Split v1: stratified 80/20, seed 42 *(superseded by D08)* | 31,982 → 25,585 + 6,397 | 39 / 6 in both parts | `splits.py::make_split(version=1)` |
| D07 | 0 | EDA data decisions: train-only lemma statistics, short abstracts kept, duplicates detected | no change (31,982) | 39 / 6 | `scripts/eda.py` |
| D08 | 0 | Split v2: stratified 80/20, duplicate abstracts grouped on one side **(current split)** | 31,982 → 25,585 + 6,397 | 39 / 6 in both parts | `splits.py::make_split(version=2)` |

## Detailed entries

### D01. Load raw projects and parse the code lists   (Phase 0, 2026-12-04, commit eb30d66)
- **What:** Read `projects.xlsx` (35,378 rows × 19 columns) unchanged and add a column `codes` by parsing
  the `euroSciVocCode` string (e.g. `"[155, 56306972, 325]"`) into a list of integers; NaN cells become `[]`.
- **Why:** the codes are stored as text holding a Python list; the label rules need real lists.
- **Input → output:** 35,378 × 19 → 35,378 × 20 (`codes` added). 3,326 NaN codes → empty lists. No row removed.
- **Evidence:** 88,930 code references, 1,005 distinct codes, all present in `SciVocCodes.xlsx`; no project
  lists the same code twice. The parsed table is cached as `data/cache/projects.parquet` (git-ignored,
  rebuilt when the xlsx is newer); the cache stores exactly the same table.
- **Alternatives considered:** `eval` (rejected: can execute arbitrary code; `ast.literal_eval` only accepts literals).
- **Code:** `src/cordis/data.py::load_projects`, `parse_codes`.

### D02. Clean the EuroSciVoc vocabulary   (Phase 0, 2026-12-04, commit eb30d66)
- **What:** Drop the 3 rows of `SciVocCodes.xlsx` whose `code` is NaN and check the remaining codes for
  duplicates. Paths are split on `/` ignoring empty segments.
- **Why:** the 3 rows have a trailing `/` in `full_code`, so their own id is missing and the last
  non-empty segment is their *parent's* id: `/27/79/483/` livestock cloning, `/25/73/30020/455/1221/73074801/`
  fixed wireless network, `/23/` other natural sciences. No project can reference a node without an id, and
  filling the id from the path would duplicate the parent's code and overwrite the parent's entry.
- **Input → output:** 1,013 → 1,010 vocabulary rows. Consequence: the level-2 area `/23/` "other natural
  sciences" can never be a label, so 41 level-2 areas remain possible.
- **Evidence:** after dropping these rows the 1,010 codes contain **no duplicates** (an earlier note in
  CLAUDE.md said 2 duplicated codes; this was checked and corrected). If a duplicate ever appeared, the
  code keeps its first row and logs a warning.
- **Alternatives considered:** fill the NaN codes from the last path segment (rejected: creates duplicate keys).
- **Code:** `src/cordis/labels.py::build_code_index`, `split_full_code`.

### D03. Build level-2 and level-1 labels   (Phase 0, 2026-12-04, commit eb30d66)
- **What:** For each project, walk its codes in the given order and take the first one whose path has
  ≥ 2 segments; its first two segments are the level-2 label (`l2_code`, e.g. `21/35`, with `l2_name`
  "basic medicine") and its first segment the level-1 label (`l1_code`, `l1_name`).
- **Why:** label definition fixed by the assignment statement.
- **Input → output:** columns `l2_code`, `l2_name`, `l1_code`, `l1_name` added; projects with no valid
  code get `None` (removed in D04).
- **Evidence:** test project 115843 (Ebola, codes `[155, 56306972, 325, 137, 1609]`) → `21/35` / `21`
  (`tests/test_labels.py`). 39 of the 41 possible level-2 areas occur; `27/85` other agricultural sciences
  and `29/95` other social sciences are never a project's label (kept with count 0 in
  `results/phase0/label_vocabulary.csv`).
- **Alternatives considered:** none (fixed by the statement); see D05 for the majority-rule variant.
- **Code:** `src/cordis/labels.py::label_codes`.

### D04. Discard projects without a valid label   (Phase 0, 2026-12-04, commit eb30d66)
- **What:** Remove projects for which D03 found no code with ≥ 2 segments.
- **Why:** they have no level-2 label to learn from (required by the statement).
- **Input → output:** 35,378 → **31,982** projects (90.40 %). Removed 3,396: 3,326 without any code and
  70 whose codes are all level-1 nodes (e.g. `[29]`). Classes: 39 level-2, 6 level-1.
- **Evidence:** the statement expects ≈ 90.31 %. The 0.09-point gap (31 projects) is explained: keeping a
  project only if its **first** code has ≥ 2 segments gives exactly 31,951 = 90.31 %. Our rule walks past a
  leading level-1 code to the first level-2 code, as the label definition says, and so keeps 31 more projects.
- **Alternatives considered:** the first-code-only rule (matches the statement's percentage exactly but
  discards 31 projects that do have a level-2 code; not adopted without the owner's decision).
- **Code:** `src/cordis/labels.py::build_labels`.

### D05. Auxiliary label columns for the ambiguity analysis   (Phase 0, 2026-12-04, commit eb30d66)
- **What:** Store per project `l2_all` / `l1_all` (ordered distinct level-2 / level-1 ancestors over **all**
  its codes) and `l2_majority` / `l1_majority` (most frequent ancestor, one vote per code, ties broken by
  first appearance). A level-1 code counts as its own level-1 ancestor.
- **Why:** to measure how ambiguous the single label is; not used as model input or target.
- **Input → output:** 4 columns added; rows unchanged (31,982).
- **Evidence:** single level-2 ancestor **32.23 %**, majority ≠ label **12.11 %**; level 1: **46.88 %** and
  **11.59 %** (statement ≈ 32 / 12 / 47 / 12). Excluding level-1 codes from `l1_all` would give 47.23 % / 11.52 %.
- **Alternatives considered:** count only codes with ≥ 2 segments at level 1 (both match the statement;
  the inclusive version is the more literal "ancestors of all its codes").
- **Code:** `src/cordis/labels.py::label_codes`; numbers in `results/phase0/ambiguity.json`.

### D06. Split v1: stratified 80/20   (Phase 0, 2026-12-04, commit eb30d66)  — superseded by D08
- **What:** Sort projects by `projectID`, then `train_test_split(test_size=0.2, stratify=l2_code,
  random_state=42)`; store the sorted IDs in `data/splits/split_v1.json`.
- **Why:** one fixed held-out test set for every experiment; stratification keeps the 39 class shares equal.
- **Input → output:** 31,982 → 25,585 train+validation / 6,397 test; 39 / 6 classes in both parts
  (smallest class `21/41`: 7 train / 2 test).
- **Evidence:** max |class share in train − class share in test| = 0.00011.
- **Alternatives considered:** a separate validation split (rejected: model selection uses CV inside train).
- **Code:** `src/cordis/splits.py::make_split(version=1)` (still reproduces the file exactly).

### D07. EDA decisions that touch the data   (Phase 0, 2026-12-04, commit eb30d66)
- **What:** (a) Term statistics use spaCy `en_core_web_sm` lemmas (lower-cased, alphabetic, non-stop-word,
  length > 1) of the **training part only**; the lemmas are cached in `data/cache/` and are not yet a model
  input. (b) Short abstracts are **kept**. (c) Duplicate abstracts are detected and counted.
- **Why:** (a) term frequencies inform preprocessing choices, so they must not see the test set;
  (b) removing rows on a length threshold would silently change the dataset; (c) identical texts in train and
  test inflate test scores.
- **Input → output:** no row or column of the modelling table changed (31,982).
- **Evidence:** 18 abstracts < 20 words (64 < 50; one is just "H2"), kept. spaCy lemmatizes "data" → "datum".
  Exact-text duplicates: 40 projects in 19 groups, **8 groups straddling split_v1** → fixed in D08.
  Boilerplate candidates (20 lowest cross-class spread among the 100 most frequent lemmas) are listed in
  `results/phase0/boilerplate_terms.csv`; the bottom of that list changes when the training set changes
  (v1 → v2: "time", "key" out; "term", "method" in), so it is a guide, not a fixed stop-word list.
- **Alternatives considered:** lemmatize all projects (unnecessary for Phase 0 statistics).
- **Code:** `scripts/eda.py::lemmatize_train`, `term_statistics`, `abstract_length`, `dataset_overview`.

### D08. Split v2: group duplicate abstracts   (Phase 0, 2026-12-04, commit pending)
- **What:** New split in which every group of projects with the same abstract lies entirely in train or
  entirely in test. Abstracts are compared after collapsing whitespace, stripping and lower-casing; the group
  id is the SHA-1 of that text. Projects are sorted by `projectID`, then
  `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `l2_code`; the first fold is the test
  set. Stored in `data/splits/split_v2.json` (same schema + `grouping`, `method`); `split_v1.json` is kept for
  traceability. `load_split()` / `apply_split()` now default to v2.
- **Why:** leakage. In split_v1, projects with identical abstracts sat on both sides, so a model could score
  them correctly by memorising the training copy.
- **Input → output:** 31,982 → **25,585 train+validation / 6,397 test** (test fraction 0.2000); 39 / 6
  classes in both parts. Smallest classes (train / test): `21/41` 7 / 2, `27/87` 20 / 4, `25/71` 24 / 6,
  `27/79` 27 / 6, `29/103` 33 / 8.
- **Evidence:** 46 projects in 22 duplicate groups (20 pairs, 2 triples; 3 groups have conflicting labels).
  Groups straddling train/test: **8 (exact text) / 11 (normalized text) in v1 → 0 in v2**. Stratification is
  preserved: max |class share in train − share in test| = 0.00016 (v1: 0.00011). Test
  `tests/test_splits.py::test_no_summary_in_both_train_and_test` fails on v1 and passes on v2.
  The `.strip()`-only key finds 19 groups; normalizing whitespace and case finds 3 more.
- **Alternatives considered:** drop duplicates (rejected: loses data and hides the 3 label-conflicting groups,
  which are informative label noise); keep v1 (rejected: known leakage, ≈ 0.2 % of test); `.strip()`-only
  grouping (rejected: misses 3 groups); near-duplicate detection, e.g. MinHash (not done: no evidence yet that
  near-duplicates matter; can be a later entry).
- **Code:** `src/cordis/splits.py::make_split(version=2)`, `summary_group_ids`, `crossing_groups`;
  `scripts/make_split.py`; comparison in `results/phase0/split_comparison.json`.
