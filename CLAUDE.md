# CLAUDE.md — dp-final-project

Context for Claude Code. Read this before every task.

## What this project is

Final project of the **Data Processing** course (Master in Telecommunication Engineering, UC3M).
Multi-class classification of the abstracts (`summary` column) of 35,378 H2020 research projects
from CORDIS into their **EuroSciVoc level-2 category** (39 classes), comparing:

- 3 text representations: **TF-IDF**, **Word2Vec** (document = mean of word vectors), **frozen BERT-family embeddings**
- 2 learners on each: **scikit-learn logistic regression** and a **PyTorch feed-forward network**
- plus a **fine-tuned Transformer** (Hugging Face), trained end to end
- the best configuration is repeated at **level 1** (6 classes)

Deadline: **11 Dec 2026, 23:59**. The repo is public and the README is the report.

**What is graded is methodology and critical analysis, not accuracy.** Every design choice must be
justified, reproducible and visible in the README (figures and tables must live in `results/`
and be embedded in the README, never only inside notebooks).

## Data (never commit it)

- Location comes from the env var `CORDIS_DATA_DIR`; default `../H2020` relative to the repo root.
- Files: `projects.xlsx` (35,378 rows, 19 columns), `SciVocCodes.xlsx` (1,013 rows: `full_path`, `title`, `code`, `full_code`).
- `*.xlsx` must be in `.gitignore`. Only code that reads them from the local path is committed.

Known facts about the raw data (verified):

- `euroSciVocCode` is a **string** holding a Python list, e.g. `"[155, 56306972, 325, 137, 1609]"` → parse with `ast.literal_eval`. 3,326 rows are NaN.
- In `SciVocCodes.xlsx`, `full_code` is the path of numeric ids, e.g. `/21/35/155`. Segment 1 = level-1 root, segment 2 = level-2 area.
- 3 rows have `code = NaN` (their `full_code` ends with `/`, so the last non-empty segment is the *parent's* id).
  They are dropped (no project can reference them; filling the code from the path would duplicate and overwrite
  the parent). One of them is `/23/` "other natural sciences", so that area can never be a label.
  The remaining 1,010 codes have **no duplicates** (checked at run time). See `src/cordis/labels.py`.
- Columns **not in the assignment statement**: `masterCall`, `subCall`, `fundingScheme`, `rcn`, `topic`, `topic_title`.
  `topic_title` (and `topic`) nearly reveal the category → **never use them as features**; only `summary` is the input of the text models.
- Median abstract length ≈ 276 words (max 587).

## Label definition (fixed by the assignment)

For each project, walk its codes **in the given order** and take the first one whose `full_code` has ≥ 2 segments;
its first two segments are the level-2 label (e.g. `21/35`), the first segment is the level-1 label.
Projects with no valid code are discarded. Control: the statement expects ≈ 90.31 % kept; our implementation gives 90.40 %.
Also store, per project, the **set of all level-2 (and level-1) ancestors** of all its codes and the **majority-rule label**:
they are needed for the ambiguity analysis.

## Methodology rules (non-negotiable)

1. **One fixed split for every experiment**: stratified by level-2 label, 80 % train+validation / 20 % test, `random_state=42`,
   with projects that share an identical abstract kept on the same side (StratifiedGroupKFold, first fold = test),
   stored as project IDs in `data/splits/split_v2.json` (committed; `load_split()` defaults to it). All experiments load it.
   `split_v1.json` (no grouping, leaked 8–11 duplicate groups) is kept only for traceability — see docs/DATA_LOG.md D08.
2. **The test set is not touched** until the evaluation phase. Hyperparameters are chosen by `StratifiedKFold(5, shuffle=True, random_state=42)`
   cross-validation (or a fixed validation split for neural models) inside train+validation.
3. **No leakage**: vectorizers, vocabularies, IDF, trained embeddings and scalers are fitted on training folds only —
   use `sklearn.pipeline.Pipeline` inside `GridSearchCV`.
4. **Model-selection metric: macro-F1** (`scoring="f1_macro"`). Always also report accuracy and the per-class report.
5. Seeds fixed everywhere (`numpy`, `random`, `torch`). Every result file records its configuration.
6. **Every operation that modifies, filters, splits, transforms or represents the data**
   (cleaning, labelling, splitting, preprocessing, vectorization, embedding, feature scaling,
   subsampling) **gets an entry in docs/DATA_LOG.md** using its template, in the same commit as
   the code. Update the README table too. Model training and evaluation are not logged there
   unless they change the data a model sees.

## Repo conventions

```
src/cordis/        reusable code (data.py, labels.py, splits.py, features/, models/, evaluation.py)
scripts/           entry points that produce results (python -m / python scripts/xx.py)
notebooks/         exploration only; thin, importing from src/
results/<phase>/   committed outputs: PNG figures, CSV/Markdown tables, JSON metrics
data/splits/       committed split files (IDs only)
tests/             pytest
```

- Python 3.11, virtualenv in `.venv/` (git-ignored), dependencies pinned in `requirements.txt`.
- Code, comments, docstrings and docs in **English**. Type hints and short docstrings on public functions.
- Figures: readable at README width, titled, labelled axes, saved at 150 dpi.
- Heavy GPU steps (BERT embeddings, fine-tuning) run on Google Colab: write them as scripts/notebooks that read the
  split file and write cached outputs (`.npy`) that the local code can reuse.
- Do not commit large artefacts (> 50 MB), caches, `.npy` embeddings or model weights.

## Working style

The project owner is learning the theory as we go and must defend every decision in an oral presentation.
When you make a non-obvious choice, state it in the code docstring and in your final summary, with the reason.
Do not silently change the label definition, the split, or the metric.