"""Phase 1 — preprocessing + TF-IDF + logistic regression: model selection only (no test set).

Usage:  python scripts/phase1_tfidf_logreg.py [--n-jobs 4]

``--n-jobs`` defaults to 4, not -1. With -1 (10 workers on a 16 GB Mac) every worker held ~1.5 GB
while building the (1,2) n-gram vocabulary (all bigrams are counted before min_df prunes them);
the machine ran out of RAM and spent the time swapping (20 min without finishing). The number of
workers changes only the speed: folds, seeds and therefore every score are identical.

Uses the train+validation part of split_v2 exclusively. Outputs go to ``results/phase1/``; the
refitted best pipeline is saved to ``models/tfidf_logreg_best.joblib`` (git-ignored).
The lemma cache (``data/cache/lemmas_v1.parquet``) is reused when its configuration matches.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from cordis import REPO_ROOT, RESULTS_DIR
from cordis.labels import build_labels
from cordis.models.tfidf_logreg import (
    MAX_ITER,
    PARAM_GRID,
    SEED,
    VECTORIZER_PARAMS,
    build_pipeline,
    n_iter_scorer,
    top_terms,
)
from cordis.plotting import ACCENT, SERIES, TEXT_MUTED, save, setup_style
from cordis.preprocess import load_or_build_lemmas, preprocess_config
from cordis.splits import SPLIT_PATH, apply_split

OUT = RESULTS_DIR / "phase1"
MODEL_PATH = REPO_ROOT / "models" / "tfidf_logreg_best.joblib"
BOILERPLATE_CSV = RESULTS_DIR / "phase0" / "boilerplate_terms.csv"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy", "n_iter": n_iter_scorer}

logger = logging.getLogger("phase1")


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def ngram_str(ng) -> str:
    return f"({ng[0]},{ng[1]})"


# 1. Preprocessing statistics ------------------------------------------------------------------
def preprocessing_stats(lemmas: pd.DataFrame) -> dict:
    return {
        "n_docs": int(len(lemmas)),
        "mean_tokens_raw": round(float(lemmas["n_tokens_raw"].mean()), 1),
        "mean_alpha_tokens": round(float(lemmas["n_alpha"].mean()), 1),
        "mean_lemmas_kept": round(float(lemmas["n_tokens"].mean()), 1),
        "median_lemmas_kept": int(lemmas["n_tokens"].median()),
        "docs_lt_10_lemmas": int((lemmas["n_tokens"] < 10).sum()),
        "docs_0_lemmas": int((lemmas["n_tokens"] == 0).sum()),
    }


# 2. Vocabulary sizes on the full train+validation set ----------------------------------------
def vocabulary_report(X_train: np.ndarray) -> pd.DataFrame:
    """Effect of min_df / max_df on the vocabulary, fitted on train+validation only."""
    rows = []
    for ng in PARAM_GRID["tfidf__ngram_range"]:
        counts = CountVectorizer(ngram_range=ng, token_pattern=VECTORIZER_PARAMS["token_pattern"]).fit_transform(X_train)
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        tf = np.asarray(counts.sum(axis=0)).ravel()
        n = counts.shape[0]
        keep_min = df >= VECTORIZER_PARAMS["min_df"]
        keep_max = df <= VECTORIZER_PARAMS["max_df"] * n
        final = keep_min & keep_max
        fitted = TfidfVectorizer(ngram_range=ng, **VECTORIZER_PARAMS).fit(X_train)
        assert len(fitted.vocabulary_) == int(final.sum())
        rows.append({
            "ngram_range": ngram_str(ng),
            "all_terms": int(len(df)),
            "df_1_terms (hapax)": int((df == 1).sum()),
            "removed_by_min_df=5": int((~keep_min).sum()),
            "removed_by_max_df=0.5": int((~keep_max).sum()),
            "final_vocabulary": int(final.sum()),
            "final_%_of_terms": round(100 * final.sum() / len(df), 1),
            "final_%_of_token_occurrences": round(100 * tf[final].sum() / tf.sum(), 1),
        })
    return pd.DataFrame(rows)


# 3. Boilerplate survival ---------------------------------------------------------------------
def boilerplate_survival(X_train: np.ndarray) -> pd.DataFrame:
    terms = pd.read_csv(BOILERPLATE_CSV)["lemma"].tolist()
    counts = CountVectorizer(token_pattern=VECTORIZER_PARAMS["token_pattern"]).fit(X_train)
    binary = counts.transform(X_train) > 0
    df_pct = 100 * np.asarray(binary.mean(axis=0)).ravel()
    fitted = TfidfVectorizer(**VECTORIZER_PARAMS).fit(X_train)
    rows = []
    for t in terms:
        if t not in counts.vocabulary_:
            rows.append({"lemma": t, "doc_freq_%_train": "–", "status": "removed by preprocessing (POS / stop list)"})
            continue
        d = round(float(df_pct[counts.vocabulary_[t]]), 1)
        status = "survives" if t in fitted.vocabulary_ else "removed by max_df=0.5"
        rows.append({"lemma": t, "doc_freq_%_train": d, "status": status})
    return pd.DataFrame(rows)


# 4. Grid search ------------------------------------------------------------------------------
def run_grid(X: np.ndarray, y: np.ndarray, n_jobs: int) -> tuple[GridSearchCV, float]:
    grid = GridSearchCV(
        build_pipeline(),
        PARAM_GRID,
        scoring=SCORING,
        refit="f1_macro",
        cv=CV,
        return_train_score=True,
        n_jobs=n_jobs,
        verbose=1,
    )
    t0 = time.time()
    grid.fit(X, y)
    return grid, time.time() - t0


def tidy_cv_results(grid: GridSearchCV) -> pd.DataFrame:
    res = pd.DataFrame(grid.cv_results_)
    res["param_tfidf__ngram_range"] = res["param_tfidf__ngram_range"].map(ngram_str)
    res["param_clf__class_weight"] = res["param_clf__class_weight"].map(lambda v: "balanced" if v == "balanced" else "None")
    return res


# 5. Validation curves ------------------------------------------------------------------------
def plot_validation_curves(res: pd.DataFrame, metric: str, best: dict, path: Path) -> None:
    combos = [(ng, cw) for ng in ("(1,1)", "(1,2)") for cw in ("None", "balanced")]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
    lo = min(res[f"mean_test_{metric}"].min(), res[f"mean_train_{metric}"].min())
    for ax, (ng, cw) in zip(axes.ravel(), combos):
        sub = res[(res["param_tfidf__ngram_range"] == ng) & (res["param_clf__class_weight"] == cw)]
        sub = sub.sort_values("param_clf__C")
        C = sub["param_clf__C"].astype(float).to_numpy()
        for split, color, label in (("train", ACCENT, "train folds"), ("test", SERIES, "validation folds")):
            m, s = sub[f"mean_{split}_{metric}"].to_numpy(), sub[f"std_{split}_{metric}"].to_numpy()
            ax.plot(C, m, color=color, lw=2, marker="o", ms=4, label=label)
            ax.fill_between(C, m - s, m + s, color=color, alpha=0.15, lw=0)
        # Circle: the C with the best mean validation score on *this* metric within the panel.
        v = sub[f"mean_test_{metric}"].to_numpy()
        i = int(np.argmax(v))
        ax.plot(C[i], v[i], marker="o", ms=10, mfc="none", mec=SERIES, mew=1.5)
        last = i == len(C) - 1  # put the label left of the point at the right edge so it stays inside
        ax.annotate(f"best C={C[i]:g}\n{v[i]:.3f}", (C[i], v[i]), textcoords="offset points",
                    xytext=(-6 if last else 6, -26), ha="right" if last else "left", fontsize=7)
        is_overall = ng == best["ngram_range"] and cw == best["class_weight"]
        if is_overall and metric != "f1_macro":
            # The model is selected by macro-F1; on other metrics its C need not be the panel's best.
            j = int(np.flatnonzero(C == best["C"])[0])
            ax.plot(C[j], v[j], marker="*", ms=12, color=ACCENT, mec="white", mew=0.8, zorder=5)
            ax.annotate(f"selected (by macro-F1)\nC={C[j]:g}: {v[j]:.3f}", (C[j], v[j]), textcoords="offset points",
                        xytext=(-8, 10), ha="right", fontsize=7)
        ax.set_title(f"ngram {ng}, class_weight={cw}" + ("  ★ selected" if is_overall else ""),
                     fontsize=9, fontweight="bold" if is_overall else "normal")
        ax.set_xscale("log")
        ax.set_ylim(max(0, lo - 0.05), 1.02)
    for ax in axes[1]:
        ax.set_xlabel("C (inverse regularization strength, log scale)")
    name = "macro-F1" if metric == "f1_macro" else "accuracy"
    for ax in axes[:, 0]:
        ax.set_ylabel(name)
    axes[0, 0].legend(loc="upper left", fontsize=7)
    fig.suptitle(f"TF-IDF + logistic regression: {name} vs C (5-fold CV on train+validation, mean ± std)",
                 x=0.02, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


# 6. Effect of class_weight -------------------------------------------------------------------
def class_weight_effect(X, y, train: pd.DataFrame, best: dict, n_jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-class F1 from out-of-fold predictions (same 5 folds), with vs without 'balanced'."""
    preds = {}
    for cw in (None, "balanced"):
        pipe = build_pipeline().set_params(tfidf__ngram_range=best["ngram_tuple"], clf__C=best["C"], clf__class_weight=cw)
        preds[cw] = cross_val_predict(pipe, X, y, cv=CV, n_jobs=n_jobs)
    labels = train["l2_code"].value_counts().index.tolist()  # sorted by size, descending
    names = train.drop_duplicates("l2_code").set_index("l2_code")["l2_name"]
    f1_none = f1_score(y, preds[None], labels=labels, average=None, zero_division=0)
    f1_bal = f1_score(y, preds["balanced"], labels=labels, average=None, zero_division=0)
    table = pd.DataFrame({
        "class": labels,
        "name": [names[c] for c in labels],
        "n_train": [int((y == c).sum()) for c in labels],
        "F1_None": f1_none.round(3),
        "F1_balanced": f1_bal.round(3),
        "delta": (f1_bal - f1_none).round(3),
    })
    best_pred = preds[best["class_weight_raw"]]
    report = pd.DataFrame(classification_report(y, best_pred, output_dict=True, zero_division=0)).T.round(4)
    return table, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    random.seed(SEED)
    np.random.seed(SEED)
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    labelled = build_labels()
    lemmas = load_or_build_lemmas(labelled)  # stateless → all kept projects (D09)
    prep = preprocessing_stats(lemmas)
    train, _test = apply_split(labelled)  # the test part is not used anywhere in this script
    lemma_by_id = lemmas.set_index("projectID")["lemmas"]
    X = lemma_by_id.loc[train["projectID"]].to_numpy()
    y = train["l2_code"].to_numpy()
    logger.info("train+validation: %d documents, %d classes", len(y), len(set(y)))

    vocab = vocabulary_report(X)
    vocab.to_csv(OUT / "vocabulary_sizes.csv", index=False)
    boiler = boilerplate_survival(X)
    boiler.to_csv(OUT / "boilerplate_survival.csv", index=False)

    grid, grid_seconds = run_grid(X, y, args.n_jobs)
    res = tidy_cv_results(grid)
    res.to_csv(OUT / "cv_results.csv", index=False)
    max_iter_used = int(res.filter(regex=r"^split\d+_test_n_iter$").to_numpy().max())
    i = grid.best_index_
    bp = grid.best_params_
    best = {
        "ngram_range": ngram_str(bp["tfidf__ngram_range"]),
        "ngram_tuple": tuple(bp["tfidf__ngram_range"]),
        "C": float(bp["clf__C"]),
        "class_weight": "balanced" if bp["clf__class_weight"] == "balanced" else "None",
        "class_weight_raw": bp["clf__class_weight"],
    }
    scores = {m: {"mean": round(float(res.loc[i, f"mean_test_{m}"]), 4), "std": round(float(res.loc[i, f"std_test_{m}"]), 4),
                  "train_mean": round(float(res.loc[i, f"mean_train_{m}"]), 4),
                  "folds": [round(float(res.loc[i, f"split{k}_test_{m}"]), 4) for k in range(CV.n_splits)]}
              for m in ("f1_macro", "accuracy")}

    plot_validation_curves(res, "f1_macro", best, OUT / "validation_curve_C.png")
    plot_validation_curves(res, "accuracy", best, OUT / "validation_curve_C_accuracy.png")

    effect, report = class_weight_effect(X, y, train, best, args.n_jobs)
    report.to_csv(OUT / "cv_classification_report_best.csv")
    oof_macro = {cw: round(float(effect[f"F1_{cw}"].mean()), 4) for cw in ("None", "balanced")}
    (OUT / "effect_class_weight.md").write_text(
        f"# Effect of `class_weight='balanced'` (ngram {best['ngram_range']}, C={best['C']:g})\n\n"
        "Per-class F1 computed from the out-of-fold predictions of the same 5 CV folds (each project is "
        "predicted once, by the model that did not see it). Rows sorted by class size in train+validation. "
        f"Macro-F1 of these pooled predictions: None {oof_macro['None']}, balanced {oof_macro['balanced']} "
        "(slightly different from the mean of per-fold macro-F1 reported by GridSearchCV).\n\n"
        f"Classes that gain with balanced: {(effect['delta'] > 0).sum()}, lose: {(effect['delta'] < 0).sum()}, "
        f"unchanged: {(effect['delta'] == 0).sum()}.\n\n" + md_table(effect) + "\n"
    )

    model = grid.best_estimator_  # refitted on all of train+validation
    sizes = train["l2_code"].value_counts()
    names = train.drop_duplicates("l2_code").set_index("l2_code")["l2_name"]
    parts = [f"# Top-10 positive-weight terms per class (best model refitted on train+validation)\n",
             f"Model: ngram {best['ngram_range']}, C={best['C']:g}, class_weight={best['class_weight']}. "
             "Weights are multinomial logistic-regression coefficients on TF-IDF features; a large positive "
             "weight means the term pushes the prediction towards that class. Classes: the 4 largest and the 4 "
             "smallest (train+validation counts).\n"]
    for code in list(sizes.index[:4]) + list(sizes.index[-4:]):
        terms = ", ".join(f"{t} ({w:.2f})" for t, w in top_terms(model, code, 10))
        parts.append(f"* **{code} {names[code]}** (n={sizes[code]}): {terms}")
    (OUT / "top_terms_per_class.md").write_text("\n".join(parts) + "\n")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    runtime = time.time() - t_start
    config = {
        "experiment": "Exp. 1 — TF-IDF + logistic regression",
        "split": str(SPLIT_PATH.relative_to(REPO_ROOT)), "data": "train+validation only (test not used)",
        "n_train": int(len(y)), "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "selection_metric": "f1_macro", "vectorizer": {k: str(v) for k, v in VECTORIZER_PARAMS.items()},
        "classifier": f"LogisticRegression(solver='lbfgs', max_iter={MAX_ITER}, random_state={SEED})",
        "param_grid": {k: [str(v) for v in vs] for k, vs in PARAM_GRID.items()},
        "preprocessing": preprocess_config(), "sklearn_version": sklearn.__version__,
    }
    result = {
        "best_params": {k: best[k] for k in ("ngram_range", "C", "class_weight")},
        "cv_scores": scores,
        "convergence": {"max_iter": MAX_ITER, "max_lbfgs_iterations_used": max_iter_used,
                        "all_converged": bool(max_iter_used < MAX_ITER)},
        "runtime_seconds": {"grid_search": round(grid_seconds, 1), "total_script": round(runtime, 1)},
        "config": config,
    }
    (OUT / "best_params.json").write_text(json.dumps(result, indent=2) + "\n")

    n_survive = int((boiler["status"] == "survives").sum())
    f, a = scores["f1_macro"], scores["accuracy"]
    summary = f"""# Phase 1 summary — preprocessing + TF-IDF + logistic regression (model selection)

Generated by `scripts/phase1_tfidf_logreg.py`. Train+validation part of `split_v2` only
({len(y):,} projects, 39 classes); **the test set was not used**. 5-fold stratified CV, selection by macro-F1.

## Preprocessing (stateless, all {prep['n_docs']:,} kept abstracts; DATA_LOG D09)

| Quantity | Value |
|---|---|
| Mean spaCy tokens per abstract (incl. punctuation) | {prep['mean_tokens_raw']} |
| Mean alphabetic tokens | {prep['mean_alpha_tokens']} |
| Mean lemmas kept (content POS, no stop words, len > 2) | {prep['mean_lemmas_kept']} (median {prep['median_lemmas_kept']}) |
| Abstracts with < 10 lemmas / with 0 lemmas | {prep['docs_lt_10_lemmas']} / {prep['docs_0_lemmas']} |

## Vocabulary on train+validation (min_df=5, max_df=0.5; DATA_LOG D10)

{md_table(vocab)}

## Boilerplate check (20 EDA boilerplate terms vs max_df=0.5)

{n_survive} of 20 survive `max_df=0.5`. See `boilerplate_survival.csv`.

{md_table(boiler)}

## Model selection

| | Value |
|---|---|
| Best parameters | ngram {best['ngram_range']}, C={best['C']:g}, class_weight={best['class_weight']} |
| CV macro-F1 (mean ± std, 5 folds) | **{f['mean']:.4f} ± {f['std']:.4f}** (train folds {f['train_mean']:.4f}) |
| CV accuracy (mean ± std) | **{a['mean']:.4f} ± {a['std']:.4f}** (train folds {a['train_mean']:.4f}) |
| Baseline (most frequent class), Phase 0 | macro-F1 0.0050, accuracy 0.1083 |
| Convergence | max lbfgs iterations used {max_iter_used} / {MAX_ITER} → all fits converged: {max_iter_used < MAX_ITER} |
| Runtime | grid search {grid_seconds / 60:.1f} min (80 fits, n_jobs={args.n_jobs}); whole script {runtime / 60:.1f} min |

Figures: `validation_curve_C.png` (macro-F1), `validation_curve_C_accuracy.png`. Tables: `cv_results.csv`,
`effect_class_weight.md`, `cv_classification_report_best.csv`, `top_terms_per_class.md`.
"""
    (OUT / "SUMMARY.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
