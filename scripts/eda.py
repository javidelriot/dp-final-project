"""Phase 0 exploratory data analysis. Writes every output to ``results/phase0/``.

Usage:  python scripts/eda.py [--n-process 4]

Which rows feed each output (leakage policy)
--------------------------------------------
* Pure dataset description (overview, class distribution, lengths, years, countries,
  label ambiguity): **all kept projects** (raw table for the overview). These numbers do not
  inform any modelling choice that could be tuned to the test set.
* Anything that informs modelling (term statistics, boilerplate terms, the dummy baseline,
  the example abstracts): **training part of the current split (split_v2) only**.

Requires ``data/splits/split_v2.json`` (``python scripts/make_split.py``).
"""

from __future__ import annotations

import argparse
import json
import logging
import textwrap
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from wordcloud import WordCloud

from cordis import RESULTS_DIR
from cordis.data import CACHE_DIR, load_projects, load_scivoc
from cordis.labels import build_labels
from cordis.plotting import ACCENT, SERIES, TEXT, TEXT_MUTED, save, setup_style
from cordis.splits import SPLIT_PATHS, apply_split, crossing_groups, load_split, summary_group_ids

OUT = RESULTS_DIR / "phase0"
SEED = 42
TOKENS_PER_WORD = 1.3  # rough WordPiece/English ratio; an assumption, not a measurement
BERT_MAX_CONTENT_TOKENS = 510  # 512 minus [CLS] and [SEP]
LEMMA_CACHE = CACHE_DIR / "lemmas_train.parquet"

logger = logging.getLogger("eda")


# ---------------------------------------------------------------------------------------------
def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub Markdown table (no `tabulate` dependency)."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def short(name: str, width: int = 42) -> str:
    return name if len(name) <= width else name[: width - 1] + "…"


# 1 -------------------------------------------------------------------------------------------
def dataset_overview(raw: pd.DataFrame, labelled: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    missing = raw.isna().sum()
    table = pd.DataFrame(
        {
            "column": raw.columns,
            "dtype": [str(t) for t in raw.dtypes],
            "missing": missing.values,
            "missing_%": (100 * missing / len(raw)).round(2).values,
            "n_unique": [raw[c].nunique() for c in raw.columns],
        }
    )
    # Duplicate abstracts (same normalized text, as used for the split grouping): leakage risk.
    keys = pd.Series(summary_group_ids(labelled["summary"]), index=labelled.index)
    dup = labelled[keys.duplicated(keep=False)]
    n_groups = keys[keys.duplicated(keep=False)].nunique()
    v1_crossing = crossing_groups(labelled, *load_split(SPLIT_PATHS[1]))
    crossing = crossing_groups(labelled, train["projectID"].tolist(), test["projectID"].tolist())
    stats = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "dup_summary_projects": int(len(dup)),
        "dup_summary_groups": int(n_groups),
        "dup_summary_groups_crossing_split_v1": int(v1_crossing),
        "dup_summary_groups_crossing_split": int(crossing),
    }
    text = f"""# Dataset overview (raw `projects.xlsx`)

* Rows: **{len(raw):,}** · Columns: **{raw.shape[1]}**
* Kept after label construction: **{len(labelled):,}** · train+validation **{len(train):,}** · test **{len(test):,}**
* Duplicate abstracts among kept projects (identical after collapsing whitespace and lower-casing):
  **{len(dup)}** projects in **{n_groups}** groups. **{v1_crossing}** groups straddled split_v1;
  **{crossing}** straddle the current split_v2, which keeps each group on one side (DATA_LOG D08).

{md_table(table)}

Notes
* `euroSciVocCode` is a string holding a Python list; parsed with `ast.literal_eval` into `codes`.
* `masterCall`, `subCall`, `fundingScheme`, `rcn`, `topic`, `topic_title` are not described in the
  assignment. `topic` / `topic_title` name the call topic and nearly reveal the category, so they are
  **never used as features**; only `summary` is the model input.
"""
    (OUT / "dataset_overview.md").write_text(text)
    return stats


# 2 -------------------------------------------------------------------------------------------
def class_distribution(labelled: pd.DataFrame) -> dict:
    rows = []
    for level in ("l2", "l1"):
        counts = labelled.groupby([f"{level}_code", f"{level}_name"]).size().sort_values(ascending=False)
        for (code, name), n in counts.items():
            rows.append({"level": int(level[1]), "code": code, "name": name, "count": int(n),
                         "pct": round(100 * n / len(labelled), 2)})
    dist = pd.DataFrame(rows)
    dist.to_csv(OUT / "class_distribution.csv", index=False)

    stats = {}
    for level, fname, height in (("l2", "class_distribution_l2.png", 8.5), ("l1", "class_distribution_l1.png", 2.8)):
        d = dist[dist["level"] == int(level[1])].sort_values("count")
        ratio = d["count"].max() / d["count"].min()
        stats[f"{level}_n_classes"] = int(len(d))
        stats[f"{level}_imbalance_ratio"] = round(float(ratio), 1)
        stats[f"{level}_largest"] = f"{d.iloc[-1]['code']} {d.iloc[-1]['name']} ({d.iloc[-1]['count']})"
        stats[f"{level}_smallest"] = f"{d.iloc[0]['code']} {d.iloc[0]['name']} ({d.iloc[0]['count']})"

        fig, ax = plt.subplots(figsize=(7.5, height))
        labels = [f"{c}  {short(n)}" for c, n in zip(d["code"], d["name"])]
        ax.barh(labels, d["count"], color=SERIES, height=0.7)
        for y, n in enumerate(d["count"]):
            ax.text(n, y, f" {n:,}", va="center", fontsize=7, color=TEXT)
        ax.set_xlim(0, d["count"].max() * 1.12)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=7 if level == "l2" else 8)
        ax.set_xlabel("Number of projects")
        lvl = "Level-2" if level == "l2" else "Level-1"
        ax.set_title(f"{lvl} class distribution ({len(d)} classes, {len(labelled):,} projects; "
                     f"largest/smallest = {ratio:.0f}×)")
        save(fig, OUT / fname)
    return stats


# 3 -------------------------------------------------------------------------------------------
def baseline(train: pd.DataFrame) -> dict:
    """Most-frequent-class baseline, 5-fold stratified CV on train+validation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    X = np.zeros((len(train), 1))
    result = {"model": "DummyClassifier(strategy='most_frequent')",
              "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
              "data": "train+validation part of split_v2", "n": int(len(train))}
    for level in ("l2", "l1"):
        y = train[f"{level}_code"].to_numpy()
        scores = cross_validate(DummyClassifier(strategy="most_frequent"), X, y, cv=cv,
                                scoring=["accuracy", "f1_macro"])
        result[level] = {
            "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
            "f1_macro_std": round(float(scores["test_f1_macro"].std()), 4),
            "n_classes": int(pd.Series(y).nunique()),
            "majority_class": str(pd.Series(y).value_counts().index[0]),
        }
    (OUT / "baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# 4 -------------------------------------------------------------------------------------------
def abstract_length(labelled: pd.DataFrame) -> dict:
    words = labelled["summary"].str.split().str.len()
    limit_words = BERT_MAX_CONTENT_TOKENS / TOKENS_PER_WORD
    over = int((words > limit_words).sum())
    stats = {
        "min": int(words.min()), "p5": int(words.quantile(0.05)), "median": int(words.median()),
        "mean": round(float(words.mean()), 1), "p95": int(words.quantile(0.95)), "max": int(words.max()),
        "n_under_20_words": int((words < 20).sum()),
        "n_under_50_words": int((words < 50).sum()),
        # Sensitivity of the estimate to the assumed ratio (technical vocabulary splits more).
        "n_over_512_tokens_by_ratio": {str(r): int((words > BERT_MAX_CONTENT_TOKENS / r).sum()) for r in (1.3, 1.4, 1.5)},
        "bert_word_limit_estimate": round(limit_words),
        "n_over_512_tokens_estimate": over,
        "pct_over_512_tokens_estimate": round(100 * over / len(words), 2),
        "assumption": f"{TOKENS_PER_WORD} WordPiece tokens per whitespace word (rough estimate)",
    }
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(words, bins=60, color=SERIES, edgecolor="white", linewidth=0.5)
    ax.axvline(words.median(), color=TEXT_MUTED, lw=1, ls="--")
    ax.text(words.median(), ax.get_ylim()[1] * 0.95, f" median {stats['median']}", color=TEXT_MUTED, fontsize=8)
    ax.axvline(limit_words, color=ACCENT, lw=1.5)
    ax.text(limit_words, ax.get_ylim()[1] * 0.8,
            f" ≈512 BERT tokens\n (~{limit_words:.0f} words at {TOKENS_PER_WORD} tok/word)\n"
            f" {stats['pct_over_512_tokens_estimate']} % above (rough estimate)", color=TEXT, fontsize=8)
    ax.set_xlabel("Words per abstract (whitespace tokens)")
    ax.set_ylabel("Number of projects")
    ax.set_title(f"Abstract length ({len(words):,} kept projects)")
    save(fig, OUT / "abstract_length.png")
    (OUT / "abstract_length.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


# 5 -------------------------------------------------------------------------------------------
def years_and_countries(labelled: pd.DataFrame) -> dict:
    years = labelled["startDate"].dt.year.dropna().astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.bar(years.index.astype(str), years.values, color=SERIES, width=0.7)
    for x, n in enumerate(years.values):
        ax.text(x, n, f"{n:,}", ha="center", va="bottom", fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Start year (startDate)")
    ax.set_ylabel("Number of projects")
    n_missing = int(labelled["startDate"].isna().sum())
    ax.set_title(f"Projects per start year (kept projects; {n_missing} without startDate)")
    save(fig, OUT / "projects_per_year.png")

    countries = labelled["coordinatorCountry"].value_counts()
    top = countries.head(20).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(top.index, top.values, color=SERIES, height=0.7)
    for y, n in enumerate(top.values):
        ax.text(n, y, f" {n:,}", va="center", fontsize=7)
    ax.set_xlim(0, top.max() * 1.1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Number of projects coordinated")
    ax.set_title(f"Top-20 coordinator countries (of {countries.size}; "
                 f"{100 * top.sum() / countries.sum():.0f} % of kept projects)")
    save(fig, OUT / "projects_per_country_top20.png")
    return {"year_min": int(years.index.min()), "year_max": int(years.index.max()),
            "n_countries": int(countries.size), "top_country": f"{countries.index[0]} ({countries.iloc[0]})"}


# 6 -------------------------------------------------------------------------------------------
def lemmatize_train(train: pd.DataFrame, n_process: int) -> pd.Series:
    """Lower-cased lemmas of alphabetic, non-stop-word tokens (len ≥ 2), cached by projectID."""
    if LEMMA_CACHE.is_file():
        cached = pd.read_parquet(LEMMA_CACHE).set_index("projectID")["lemmas"]
        if set(cached.index) == set(train["projectID"]):
            return cached.loc[train["projectID"]].apply(list)
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])  # lemmatizer needs tagger only
    logger.info("Lemmatizing %d training abstracts with spaCy (n_process=%d)…", len(train), n_process)
    lemmas = [
        [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop and len(t) > 1]
        for doc in nlp.pipe(train["summary"].tolist(), batch_size=200, n_process=n_process)
    ]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"projectID": train["projectID"].to_numpy(), "lemmas": lemmas}).to_parquet(LEMMA_CACHE, index=False)
    return pd.Series(lemmas, index=train["projectID"].to_numpy())


def term_statistics(train: pd.DataFrame, n_process: int) -> dict:
    lemmas = lemmatize_train(train, n_process)
    freq = Counter(l for doc in lemmas for l in doc)
    top30 = pd.Series(dict(freq.most_common(30)))

    # Boilerplate = frequent AND spread evenly over classes. For the 100 lemmas with the highest
    # document frequency, compute the share of each class's documents containing the lemma and
    # its coefficient of variation (CV) across the 39 classes. Low CV = equally common in every
    # field = no class information. The 20 lowest-CV terms are listed.
    doc_sets = [set(d) for d in lemmas]
    df_counts = Counter(l for s in doc_sets for l in s)
    cand = [l for l, _ in df_counts.most_common(100)]
    y = train["l2_code"].to_numpy()
    presence = pd.DataFrame({l: [l in s for s in doc_sets] for l in cand})
    per_class = presence.groupby(y).mean()
    terms = pd.DataFrame({
        "lemma": cand,
        "doc_freq_pct": (100 * presence.mean()).round(1).values,
        "count": [freq[l] for l in cand],
        "class_df_cv": (per_class.std() / per_class.mean()).round(3).values,
        "min_class_df_pct": (100 * per_class.min()).round(1).values,
    })
    boiler = terms.sort_values("class_df_cv").head(20).reset_index(drop=True)
    boiler.to_csv(OUT / "boilerplate_terms.csv", index=False)
    terms.sort_values("class_df_cv").to_csv(OUT / "top100_terms_class_spread.csv", index=False)

    is_boiler = set(boiler["lemma"])
    t = top30.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = [ACCENT if l in is_boiler else SERIES for l in t.index]
    ax.barh(t.index, t.values, color=colors, height=0.7)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Occurrences in training abstracts")
    ax.set_title(f"Top-30 lemmas after stop-word removal (train, {len(train):,} abstracts)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES, label="other"),
                       Patch(color=ACCENT, label="boilerplate (20 lowest class-spread CV)")],
              loc="lower right", fontsize=8)
    save(fig, OUT / "top_terms.png")

    wc = WordCloud(width=1600, height=800, background_color="white", prefer_horizontal=1.0,
                   random_state=SEED, color_func=lambda *a, **k: SERIES, max_words=150)
    wc.generate_from_frequencies(dict(freq.most_common(150)))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("150 most frequent lemmas in training abstracts (size ∝ frequency)")
    save(fig, OUT / "wordcloud.png")
    return {"vocab_size": len(freq), "n_tokens": int(sum(freq.values())),
            "top10": list(top30.index[:10]), "boilerplate": list(boiler["lemma"])}


# 7 -------------------------------------------------------------------------------------------
def examples_by_class(train: pd.DataFrame) -> None:
    sizes = train["l2_code"].value_counts()  # descending
    mid = len(sizes) // 2
    picks = [("largest", sizes.index[0]), ("mid-size", sizes.index[mid - 1]),
             ("mid-size", sizes.index[mid]), ("smallest", sizes.index[-1])]
    parts = ["# Example abstracts by class (train, first 300 characters)\n",
             "Classes: the largest, the two around the median class size, and the smallest "
             "(sizes counted on the training part). The first two training projects of each class "
             "(file order) are shown.\n"]
    for kind, code in picks:
        sub = train[train["l2_code"] == code].head(2)
        parts.append(f"## {code} · {sub['l2_name'].iloc[0]} ({kind}, {sizes[code]} train projects)\n")
        for _, r in sub.iterrows():
            text = " ".join(r["summary"].split())[:300]
            parts.append(f"* **{r['projectID']} – {r['acronym']}**: {text}…\n")
    (OUT / "examples_by_class.md").write_text("\n".join(parts))


# 8 -------------------------------------------------------------------------------------------
def ambiguity(labelled: pd.DataFrame) -> dict:
    pct = lambda m: round(100 * float(m.mean()), 2)  # noqa: E731
    n_l2 = labelled["l2_all"].str.len()
    res = {
        "n_projects": int(len(labelled)),
        "l2_single_ancestor_pct": pct(n_l2 == 1),
        "l2_majority_differs_pct": pct(labelled["l2_majority"] != labelled["l2_code"]),
        "l1_single_ancestor_pct": pct(labelled["l1_all"].str.len() == 1),
        "l1_majority_differs_pct": pct(labelled["l1_majority"] != labelled["l1_code"]),
        "l2_n_ancestors_distribution": {int(k): int(v) for k, v in n_l2.value_counts().sort_index().items()},
        "statement_expected": {"l2_single": 32, "l2_majority_differs": 12, "l1_single": 47, "l1_majority_differs": 12},
    }
    (OUT / "ambiguity.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT / "ambiguity.md").write_text(
        "| level | projects with a single ancestor | majority label ≠ first-valid-code label |\n"
        "|---|---|---|\n"
        f"| level 2 | {res['l2_single_ancestor_pct']} % (statement ≈ 32 %) | {res['l2_majority_differs_pct']} % (≈ 12 %) |\n"
        f"| level 1 | {res['l1_single_ancestor_pct']} % (statement ≈ 47 %) | {res['l1_majority_differs_pct']} % (≈ 12 %) |\n"
    )

    dist = n_l2.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(dist.index.astype(str), dist.values, color=SERIES, width=0.7)
    for x, n in enumerate(dist.values):
        share = 100 * n / len(labelled)
        ax.text(x, n, f"{share:.1f} %" if share >= 0.1 else f"n = {n}", ha="center", va="bottom", fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Number of distinct level-2 areas among a project's codes (len(l2_all))")
    ax.set_ylabel("Number of projects")
    ax.set_title(f"Label ambiguity: only {res['l2_single_ancestor_pct']} % of projects map to a single level-2 area")
    save(fig, OUT / "ambiguity_l2_count.png")
    return res


# Summary -------------------------------------------------------------------------------------
def write_summary(n_total: int, labelled, train, test, ov, cls, base, length, geo, terms, amb) -> None:
    rows = [
        ("Raw projects", f"{n_total:,}"),
        ("Kept (≥ 1 code with ≥ 2 segments)", f"{len(labelled):,} ({100 * len(labelled) / n_total:.2f} %; statement ≈ 90.31 %)"),
        ("Train+validation / test (split_v2)", f"{len(train):,} / {len(test):,}"),
        ("Level-2 classes / level-1 classes", f"{cls['l2_n_classes']} / {cls['l1_n_classes']}"),
        ("Level-2 largest class", cls["l2_largest"]),
        ("Level-2 smallest class", cls["l2_smallest"]),
        ("Imbalance ratio largest/smallest (L2 / L1)", f"{cls['l2_imbalance_ratio']}× / {cls['l1_imbalance_ratio']}×"),
        ("Baseline L2 (most frequent, 5-fold CV on train): accuracy / macro-F1",
         f"{base['l2']['accuracy_mean']:.4f} / {base['l2']['f1_macro_mean']:.4f}"),
        ("Baseline L1: accuracy / macro-F1", f"{base['l1']['accuracy_mean']:.4f} / {base['l1']['f1_macro_mean']:.4f}"),
        ("L2: single ancestor / majority ≠ label", f"{amb['l2_single_ancestor_pct']} % / {amb['l2_majority_differs_pct']} %"),
        ("L1: single ancestor / majority ≠ label", f"{amb['l1_single_ancestor_pct']} % / {amb['l1_majority_differs_pct']} %"),
        ("Abstract words: min / median / mean / p95 / max",
         f"{length['min']} / {length['median']} / {length['mean']} / {length['p95']} / {length['max']}"),
        ("Abstracts > 512 BERT tokens (rough, 1.3 tok/word)",
         f"{length['n_over_512_tokens_estimate']:,} ({length['pct_over_512_tokens_estimate']} %); "
         f"{length['n_over_512_tokens_by_ratio']['1.5']} at 1.5 tok/word"),
        ("Abstracts with < 20 / < 50 words (kept, not removed)", f"{length['n_under_20_words']} / {length['n_under_50_words']}"),
        ("Duplicate abstracts: projects / groups", f"{ov['dup_summary_projects']} / {ov['dup_summary_groups']}"),
        ("Duplicate groups straddling train/test: split_v1 → split_v2",
         f"{ov['dup_summary_groups_crossing_split_v1']} → {ov['dup_summary_groups_crossing_split']}"),
        ("Start years / coordinator countries", f"{geo['year_min']}–{geo['year_max']} / {geo['n_countries']}"),
        ("Train vocabulary (lemmas, no stop words) / tokens", f"{terms['vocab_size']:,} / {terms['n_tokens']:,}"),
    ]
    table = md_table(pd.DataFrame(rows, columns=["Quantity", "Value"]))
    boiler = ", ".join(terms["boilerplate"])
    text = f"""# Phase 0 summary

Generated by `scripts/eda.py`. Description statistics use all kept projects; term statistics and
the baseline use only the training part of `data/splits/split_v2.json`.

**Why split v2:** in split_v1, {ov['dup_summary_groups_crossing_split_v1']} groups of identical abstracts had copies in both train and test
(leakage); split_v2 keeps every such group on one side. See `docs/DATA_LOG.md` (D08).

{table}

**Domain boilerplate** (frequent lemmas spread most evenly across the 39 classes, see
`boilerplate_terms.csv`): {boiler}.
Note: spaCy's `en_core_web_sm` lemmatizes "data" to "datum" (it treats "data" as a plural).

Figures: `class_distribution_l2.png`, `class_distribution_l1.png`, `abstract_length.png`,
`projects_per_year.png`, `projects_per_country_top20.png`, `top_terms.png`, `wordcloud.png`,
`ambiguity_l2_count.png`.
"""
    (OUT / "SUMMARY.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-process", type=int, default=4, help="spaCy worker processes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)

    projects = load_projects()
    raw = projects.drop(columns="codes")  # the 19 original columns, untouched
    labelled = build_labels(projects, load_scivoc())
    train, test = apply_split(labelled)

    ov = dataset_overview(raw, labelled, train, test)
    cls = class_distribution(labelled)
    base = baseline(train)
    length = abstract_length(labelled)
    geo = years_and_countries(labelled)
    terms = term_statistics(train, args.n_process)
    examples_by_class(train)
    amb = ambiguity(labelled)
    write_summary(len(raw), labelled, train, test, ov, cls, base, length, geo, terms, amb)
    print(textwrap.dedent((OUT / "SUMMARY.md").read_text()))


if __name__ == "__main__":
    main()
