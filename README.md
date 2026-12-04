# dp-final-project
Final Project of the subject Data Processing from Telecomunication MSc at uc3m

## Data processing log

Every operation that modifies, filters, splits or represents the data is recorded in
[docs/DATA_LOG.md](docs/DATA_LOG.md), with its reason, its effect on row and class counts, the alternatives
considered and the code that implements it.

| # | Operation | Rows in → out | Classes (L2 / L1) |
|---|---|---|---|
| D01 | Load `projects.xlsx`, parse `euroSciVocCode` into code lists | 35,378 → 35,378 | – |
| D02 | Clean the EuroSciVoc vocabulary (drop 3 code-less rows; no duplicates) | 1,013 → 1,010 vocabulary rows | – |
| D03 | Level-2 / level-1 labels by the first-valid-code rule | 35,378 → 35,378 | 39 / 6 |
| D04 | Discard projects without a valid level-2 code | 35,378 → 31,982 (90.40 %) | 39 / 6 |
| D05 | Auxiliary ancestor and majority-label columns (ambiguity analysis only) | 31,982 → 31,982 | 39 / 6 |
| D06 | Split v1: stratified 80/20, seed 42 *(superseded by D08)* | 31,982 → 25,585 + 6,397 | 39 / 6 |
| D07 | EDA decisions: train-only term statistics, short abstracts kept, duplicates detected | no change | 39 / 6 |
| D08 | **Split v2** (current): stratified 80/20 keeping identical abstracts on one side | 31,982 → 25,585 + 6,397 | 39 / 6 |
| D09 | Lemmatization and token filtering (spaCy; content words only, no stop words); stateless | 31,982 → 31,982 lemma strings | 39 / 6 |
| D10 | TF-IDF (min_df=5, max_df=0.5, sublinear tf), fitted inside each CV fold; unigrams + bigrams selected | 25,585 → 25,585 × 125,681 features | 39 / 6 |
