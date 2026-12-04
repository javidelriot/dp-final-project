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
| D09 | 1 | Lemmatization + token filters (spaCy, content POS, no stop words); stateless, cached | 31,982 → 31,982 lemma strings | 39 / 6 | `preprocess.py::load_or_build_lemmas` |
| D10 | 1 | TF-IDF vectorization (min_df=5, max_df=0.5, sublinear tf), fitted inside each CV fold | 25,585 → 25,585 × 125,681 (best: unigrams + bigrams) | 39 / 6 | `models/tfidf_logreg.py::build_pipeline` |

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

### D08. Split v2: group duplicate abstracts   (Phase 0, 2026-12-04, commit d7fdb4c)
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

### D09. Text preprocessing: lemmatization and token filtering   (Phase 1, 2026-12-04, commit pending)
- **What:** Each abstract (`summary`) is run through spaCy `en_core_web_sm` 3.8.0 (parser and NER disabled)
  and reduced to a space-joined string of lower-cased lemmas of the tokens that are alphabetic, not in spaCy's
  stop list, tagged NOUN / VERB / ADJ / PROPN, and whose lemma has > 2 characters. The lemma `datum` is
  rewritten to `data`. No custom boilerplate stop-list: corpus-wide frequent words are left to `max_df` (D10).
- **Why:** reduces inflectional variants to one feature ("studies", "studied" → "study") and removes function
  words, numbers and punctuation, which carry little topical information. The step is **stateless**: each
  document is processed on its own and no statistic of the corpus is learned, so applying it to all documents
  before the split leaks nothing. It is run once on all kept projects and cached.
- **Input → output:** 31,982 abstracts → 31,982 lemma strings (`data/cache/lemmas_v1.parquet`, columns
  `projectID`, `lemmas`, `n_tokens`, `n_tokens_raw`, `n_alpha`; configuration in `lemmas_v1.json`). No rows
  removed; classes unchanged (39 / 6).
- **Evidence:** mean tokens per abstract 310.6 (spaCy tokens incl. punctuation) → 267.2 alphabetic → **151.9
  lemmas kept** (median 158). 13 of the 31,982 abstracts keep < 10 lemmas; all 13 are title-like texts
  of 1–16 words (e.g. "Integrated Genomics Research Centre", "KAM and EIMC"), the same kind of short summaries
  kept in D07. They are kept, not removed. One ("H2020") keeps 0 lemmas: its TF-IDF vector is all zeros, so a
  linear model can only assign it the class favoured by the intercepts. Test `tests/test_preprocess.py` fixes
  the output of a reference sentence and checks that a document's output does not depend on the batch it is
  processed in.
- **Alternatives considered:** keep all POS (more noise from adverbs/auxiliaries); a custom stop-list of the
  EDA boilerplate terms (rejected: it would be a hand-made choice partly informed by data; `max_df` is the
  standard, data-driven and fold-safe mechanism, statement Appendix A.1); stemming (cruder, less readable
  features for interpretation).
- **Code:** `src/cordis/preprocess.py::lemmatize`, `load_or_build_lemmas`.

### D10. TF-IDF vectorization, fitted inside the cross-validation folds   (Phase 1, 2026-12-04, commit pending)
- **What:** The lemma strings of D09 are turned into TF-IDF vectors by `TfidfVectorizer(min_df=5, max_df=0.5,
  sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", norm="l2")`, with `ngram_range` (1,1) or (1,2) chosen by
  cross-validation; **(1,2) was selected** (Phase 1 summary). `min_df=5` drops terms that occur in fewer than 5
  documents, `max_df=0.5` drops terms that occur in more than half of them, `sublinear_tf` replaces a raw count
  *tf* by 1 + log *tf*, and each document vector is scaled to unit length. The token pattern accepts every
  whitespace-separated lemma, so D09 stays the only token filter (the default pattern drops 1-character tokens;
  D09 already removes them, so today the result is the same, but the filter is not hidden in two places).
- **Why:** unlike D09, this step is **stateful**: the vocabulary, the document frequencies behind
  `min_df`/`max_df` and the IDF weights are learned from a corpus. It is therefore the first step of a
  `Pipeline` evaluated by `GridSearchCV`, so in every one of the 5 folds it is fitted on the 4 training folds
  only and merely applied to the validation fold; the selected pipeline is then refitted on all of
  train+validation. Fitting it once on train+validation before the CV would let the validation folds shape the
  vocabulary and IDF, i.e. leak into the scores used for model selection. The test set is not involved at all.
- **Input → output:** 25,585 train+validation lemma strings → sparse matrix of 25,585 × 17,378 (unigrams) or
  25,585 × 125,681 (unigrams + bigrams) for the final refit; inside a CV fold the 20,468 training documents give
  ≈ 15.5 k / ≈ 99 k features (measured on one fold). No rows removed; classes unchanged (39 / 6).
- **Evidence** (`results/phase1/vocabulary_sizes.csv`, computed on all of train+validation):

  | ngram | distinct terms | in 1 document | removed by `min_df=5` | removed by `max_df=0.5` | kept | share of terms kept | share of occurrences kept |
  |---|---|---|---|---|---|---|---|
  | (1,1) | 81,237 | 48,136 (59 %) | 63,856 | 3 | 17,378 | 21.4 % | 94.5 % |
  | (1,2) | 1,877,821 | 1,411,098 (75 %) | 1,752,137 | 3 | 125,681 | 6.7 % | 68.1 % |

  The vocabulary follows Zipf's law: most distinct terms are rare (59 % of the lemmas and 75 % of the n-grams
  appear in a single document), so `min_df=5` removes 79 % of the distinct lemmas but, together with `max_df`,
  only 5.5 % of the lemma occurrences. Compared with Phase 0's 84,124 train lemmas (D07: all POS, length > 1,
  same split v2 train; the 84,334 quoted earlier is the split v1 figure), the D09 filters remove ≈ 2,900
  distinct lemmas before vectorization.
  **Boilerplate check:** `max_df=0.5` removes only 3 terms (`project` 63 % of documents, `develop` 52 %,
  `new` 51 %). **17 of the 20 boilerplate terms found in the EDA survive** (`provide`, `aim`, `base`,
  `development`, `approach`, `use`… all between 12 % and 41 % of documents;
  `results/phase1/boilerplate_survival.csv`). They stay as features with low IDF; the classifier must learn to
  ignore them. A lower `max_df` (e.g. 0.2–0.3) as a grid hyperparameter is the fold-safe way to test whether
  removing them helps; it was not in the Phase 1 grid.
  Practical note: counting the 1.9 M distinct n-grams costs ≈ 1.7 GB per worker; with 10 parallel workers the
  16 GB machine ran out of memory, so the grid runs with `n_jobs=4` (results are identical; only speed changes).
- **Alternatives considered:** fit the vectorizer once before the CV (rejected: leakage, see *Why*); raw counts
  or binary features instead of sublinear TF-IDF (rejected: without IDF, words common to all classes weigh as
  much as discriminative ones; without the log, a term repeated 10 times counts 10× instead of ≈ 3×); `max_features` cap (rejected: an arbitrary cut by frequency, while `min_df` has a
  direct meaning); a hand-made stop-list for the boilerplate (rejected in D09); lower `max_df` (possible
  follow-up, above); character n-grams (out of scope).
- **Code:** `src/cordis/models/tfidf_logreg.py::build_pipeline` (`VECTORIZER_PARAMS`, `PARAM_GRID`);
  `scripts/phase1_tfidf_logreg.py::vocabulary_report`, `boilerplate_survival`.
