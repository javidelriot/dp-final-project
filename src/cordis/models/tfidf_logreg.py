"""Experiment 1: TF-IDF + multinomial logistic regression (DATA_LOG D10).

The vectorizer is *stateful* (it learns a vocabulary and IDF weights from the documents it is
fitted on), so it lives inside a ``Pipeline``: within ``GridSearchCV`` it is re-fitted on the
training folds of every split and only *applied* to the validation fold. No statistic of a
validation fold, or of the test set, reaches the model.

Non-obvious choices
-------------------
* ``token_pattern=r"(?u)\\b\\w+\\b"``: the input is already a space-joined list of lemmas
  (``cordis.preprocess``), so every token is kept as is; the default pattern would only drop
  1-character tokens, which preprocessing already removed.
* ``sublinear_tf=True``: replaces raw counts ``tf`` by ``1 + log(tf)``, so a term repeated
  10 times in one abstract does not weigh 10× more than a single mention.
* Convergence is checked through a scorer that returns the number of lbfgs iterations of each
  fitted model (``n_iter``). Warnings raised inside joblib worker processes do not reliably reach
  the parent process, whereas scores are always collected in ``cv_results_``. A fit has
  converged iff ``n_iter < max_iter``.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SEED = 42
MAX_ITER = 3000
VECTORIZER_PARAMS = dict(min_df=5, max_df=0.5, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.1, 1, 10, 100],
    "clf__class_weight": [None, "balanced"],
}


def build_pipeline(max_iter: int = MAX_ITER, solver: str = "lbfgs") -> Pipeline:
    """TF-IDF vectorizer followed by a multinomial logistic regression (lbfgs, L2 penalty)."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**VECTORIZER_PARAMS)),
            ("clf", LogisticRegression(max_iter=max_iter, solver=solver, random_state=SEED)),
        ]
    )


def n_iter_scorer(estimator: Pipeline, X, y) -> float:
    """'Score' = lbfgs iterations used by the fitted classifier (for convergence bookkeeping)."""
    return float(np.max(estimator.named_steps["clf"].n_iter_))


def top_terms(pipeline: Pipeline, label: str, k: int = 10) -> list[tuple[str, float]]:
    """The ``k`` features with the largest positive coefficient for class ``label``."""
    clf = pipeline.named_steps["clf"]
    vocab = pipeline.named_steps["tfidf"].get_feature_names_out()
    row = clf.coef_[list(clf.classes_).index(label)]
    idx = np.argsort(row)[::-1][:k]
    return [(str(vocab[i]), float(row[i])) for i in idx]
