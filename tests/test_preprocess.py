"""Tests of the stateless lemmatization (DATA_LOG D09)."""

from __future__ import annotations

import pytest

spacy = pytest.importorskip("spacy")
if not spacy.util.is_package("en_core_web_sm"):
    pytest.skip("spaCy model en_core_web_sm not installed", allow_module_level=True)

from cordis.preprocess import lemmatize  # noqa: E402

SENTENCE = (
    "The project will develop new data-driven methods to analyse the 3 main datasets, "
    "and researchers have studied CO2 emissions in Europe."
)


def test_fixed_sentence():
    # Dropped: stop words (the, will, to, and, in), the auxiliary "have", the number "3",
    # the non-alphabetic "CO2" and punctuation. "data" is kept as "data" (override of spaCy's "datum").
    out = lemmatize([SENTENCE])
    assert out["lemmas"].iloc[0] == "project develop new data drive method analyse main dataset researcher study emission europe"
    assert out["n_tokens"].iloc[0] == 13


def test_stateless():
    """A document's output does not depend on the other documents in the batch."""
    alone = lemmatize([SENTENCE])["lemmas"].iloc[0]
    batched = lemmatize(["Quantum sensors measure gravity.", SENTENCE, "Clinical trials of vaccines."])
    assert batched["lemmas"].iloc[1] == alone
