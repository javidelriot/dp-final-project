"""Stateless text preprocessing: spaCy lemmatization with token filters (DATA_LOG D09).

Each abstract is processed on its own; nothing is learned from the corpus (no vocabulary, no
frequencies). That is why it can be run once on all kept projects, before any split, without
leakage, and cached. Every corpus statistic (vocabulary, IDF, ``min_df``/``max_df``) is learned
later, inside the cross-validation folds (see ``cordis.models.tfidf_logreg``).

Filters (in this order), per spaCy token:
* ``is_alpha`` (drops numbers, punctuation, mixed tokens such as "CO2" or "H2020"),
* ``not is_stop`` (spaCy's English stop list, applied to the token),
* POS in {NOUN, VERB, ADJ, PROPN} (content words; drops adverbs, auxiliaries, determiners…),
* ``len(lemma) > 2`` (drops leftovers such as "al" from "et al." and unit symbols),
then the lemma is lower-cased and the override ``datum → data`` is applied (spaCy lemmatizes
"data" as the plural of "datum", which is never what these abstracts mean; see D07).

Non-obvious choices
-------------------
* The parser and NER are disabled: the lemmatizer only needs the tagger and attribute ruler,
  and this makes the pass ~3× faster.
* ``n_process`` defaults to ``min(4, cores - 1)``, not ``cores - 1``. Measured on a 10-core M-series
  Mac, 4,000 abstracts: 1 process 28.5 s, 4 processes 15.8 s, 9 processes 17.2 s; a full run with
  9 processes took 17 min (workers starved). The small model is fast, so inter-process transfer of
  documents dominates beyond a few workers. The output does not depend on ``n_process``.
* The cache is keyed by the full configuration (spaCy + model versions, filters). If any of it
  changes, the cache is rebuilt instead of being silently reused.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable

import pandas as pd

from cordis.data import CACHE_DIR

logger = logging.getLogger(__name__)

SPACY_MODEL = "en_core_web_sm"
KEEP_POS = ("ADJ", "NOUN", "PROPN", "VERB")
MIN_LEMMA_LEN = 3  # i.e. len(lemma) > 2
LEMMA_OVERRIDES = {"datum": "data"}
DISABLE = ("parser", "ner")
BATCH_SIZE = 256

LEMMA_CACHE = CACHE_DIR / "lemmas_v1.parquet"
LEMMA_CONFIG = CACHE_DIR / "lemmas_v1.json"


def default_n_process() -> int:
    """Worker processes for ``nlp.pipe`` (see module docstring for the measurement behind 4)."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def _load_nlp():
    import spacy

    return spacy.load(SPACY_MODEL, disable=list(DISABLE))


def preprocess_config() -> dict:
    """Full description of the preprocessing, stored next to the cache and in result files."""
    import spacy

    nlp = _load_nlp()
    return {
        "spacy_version": spacy.__version__,
        "model": SPACY_MODEL,
        "model_version": nlp.meta["version"],
        "disabled_components": list(DISABLE),
        "filters": ["is_alpha", "not is_stop", f"pos in {list(KEEP_POS)}", f"len(lemma) >= {MIN_LEMMA_LEN}"],
        "lowercase": True,
        "lemma_overrides": LEMMA_OVERRIDES,
    }


def _doc_to_lemmas(doc) -> list[str]:
    out = []
    for t in doc:
        if not t.is_alpha or t.is_stop or t.pos_ not in KEEP_POS:
            continue
        lemma = t.lemma_.lower()
        if len(lemma) < MIN_LEMMA_LEN:
            continue
        out.append(LEMMA_OVERRIDES.get(lemma, lemma))
    return out


def lemmatize(texts: Iterable[str], n_process: int = 1, nlp=None) -> pd.DataFrame:
    """Lemmatize ``texts``. Returns columns ``lemmas`` (space-joined), ``n_tokens`` (kept lemmas),
    ``n_tokens_raw`` (all spaCy tokens, punctuation included) and ``n_alpha`` (alphabetic tokens)."""
    nlp = nlp or _load_nlp()
    rows = []
    for doc in nlp.pipe(texts, batch_size=BATCH_SIZE, n_process=n_process):
        lemmas = _doc_to_lemmas(doc)
        rows.append({"lemmas": " ".join(lemmas), "n_tokens": len(lemmas),
                     "n_tokens_raw": len(doc), "n_alpha": sum(t.is_alpha for t in doc)})
    return pd.DataFrame(rows)


def load_or_build_lemmas(labelled: pd.DataFrame, n_process: int | None = None) -> pd.DataFrame:
    """Return the lemma table for every project in ``labelled`` (cached in ``data/cache``).

    The cache is reused only if its configuration matches exactly and it contains every requested
    projectID; otherwise all of ``labelled`` is lemmatized and the cache replaced. Build it from the
    full labelled table (as the Phase 1 script does) so that subsets are always served from it.
    Output columns: ``projectID``, ``lemmas``, ``n_tokens``, ``n_tokens_raw``, ``n_alpha``,
    in the row order of ``labelled``.
    """
    config = preprocess_config()
    ids = labelled["projectID"]
    if LEMMA_CACHE.is_file() and LEMMA_CONFIG.is_file():
        cached_cfg = json.loads(LEMMA_CONFIG.read_text())
        cached = pd.read_parquet(LEMMA_CACHE)
        # Reuse when the configuration matches and the cache covers every requested project
        # (a request for a subset, e.g. train only, must not rebuild and shrink the cache).
        if cached_cfg.get("config") == config and set(ids) <= set(cached["projectID"]):
            logger.info("Reusing lemma cache %s", LEMMA_CACHE)
            return cached.set_index("projectID").loc[ids].reset_index()
        logger.info("Lemma cache is stale (config or projects changed); rebuilding")

    n_process = n_process or default_n_process()
    logger.info("Lemmatizing %d abstracts with %s (n_process=%d)…", len(ids), SPACY_MODEL, n_process)
    table = lemmatize(labelled["summary"].tolist(), n_process=n_process)
    table.insert(0, "projectID", ids.to_numpy())

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(LEMMA_CACHE, index=False)
    LEMMA_CONFIG.write_text(json.dumps({"config": config, "n_docs": len(table)}, indent=2) + "\n")
    return table
