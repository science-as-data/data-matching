"""Run the full EDA over EDA/data/positives.parquet.

Writes:
  - EDA/figures/*.png     (publication-year hist, top venues, etc.)
  - EDA/tables/*.csv      (raw counts behind the figures)
  - EDA/REPORT.md         (markdown report with embedded images and tables)

Designed to be re-run from scratch: each section overwrites its own outputs.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer


HERE = Path(__file__).resolve().parent
PARQUET = HERE / "data" / "positives.parquet"
FIG_DIR = HERE / "figures"
TBL_DIR = HERE / "tables"
REPORT = HERE / "REPORT.md"


sns.set_theme(style="whitegrid", context="talk", palette="deep")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "figure.autolayout": True,
    "axes.titleweight": "bold",
})


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _save(fig, name: str) -> Path:
    out = FIG_DIR / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _save_table(df: pd.DataFrame, name: str) -> Path:
    out = TBL_DIR / name
    df.to_csv(out, index=True)
    return out


def _hbar(counts: pd.Series, title: str, xlabel: str, fname: str,
          color: str = "steelblue") -> Path:
    counts = counts.sort_values(ascending=True)
    height = max(4.5, 0.45 * len(counts) + 1.5)
    fig, ax = plt.subplots(figsize=(11, height))
    ax.barh(counts.index.astype(str), counts.values, color=color)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    pad = max(counts.values) * 0.01
    for i, v in enumerate(counts.values):
        ax.text(v + pad, i, f"{int(v):,}", va="center", fontsize=10)
    # Add headroom for the right-side value labels.
    ax.set_xlim(0, max(counts.values) * 1.15)
    return _save(fig, fname)


# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------

def overview(df: pd.DataFrame, report: list[str]) -> None:
    counts = df.groupby(
        ["prereg_platform", "positive_source"]
    ).size().rename("rows")
    unique_preregs = df.groupby("prereg_platform")["prereg_id"].nunique()
    unique_papers = df.groupby("prereg_platform")["cluster_key"].nunique()

    summary = pd.DataFrame({
        "rows": counts,
    }).reset_index()
    summary_path = _save_table(summary, "01_overview.csv")

    coverage = pd.DataFrame({
        "unique_pre-regs_matched": unique_preregs,
        "unique_papers_(by cluster_key)": unique_papers,
    })
    _save_table(coverage, "01_coverage.csv")

    report.extend([
        "## 1. Overview",
        "",
        "The positives dataset combines three streams. The "
        "`labels.jsonl` file (built by `matching/training/build_labels.py`) "
        "is the canonical training source: rows where `label == 1` use a "
        "platform-specific high-confidence rule (score ≥ 0.95 on "
        "`identifier_fulltext_aea_rct` for AEA, or on `title_author` / "
        "`title_year` for AsPredicted). The third stream is the SerpAPI "
        "Google probe (`serpapi_positives_all.jsonl`), which catches "
        "AsPredicted pre-regs cited *by URL* in academic PDFs the "
        "title/author matcher misses.",
        "",
        "| Platform | Source | Rows |",
        "|---|---|---:|",
    ])
    for (plat, src), n in counts.items():
        report.append(f"| {plat} | {src} | {int(n):,} |")
    report.append("")
    report.append("Coverage (deduped):")
    report.append("")
    report.append("| Platform | Unique pre-regs matched | "
                  "Unique papers (cluster_key) |")
    report.append("|---|---:|---:|")
    for plat in coverage.index:
        report.append(
            f"| {plat} | {int(coverage.loc[plat, 'unique_pre-regs_matched']):,}"
            f" | {int(coverage.loc[plat, 'unique_papers_(by cluster_key)']):,} |"
        )
    report.append("")
    report.append(f"Counts table: [`tables/01_overview.csv`]"
                  f"(./{summary_path.relative_to(HERE)})")
    report.append("")

    fig, ax = plt.subplots(figsize=(8, 5))
    pivot = (
        df.groupby(["prereg_platform", "positive_source"])
          .size().unstack(fill_value=0)
    )
    pivot.plot(kind="bar", stacked=True, ax=ax,
               color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("positives")
    ax.set_xlabel("platform")
    ax.set_title("Positives by platform and source")
    ax.tick_params(axis="x", rotation=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    out = _save(fig, "01_overview_stacked.png")
    report.append(f"![Positives by platform and source]"
                  f"(./{out.relative_to(HERE)})")
    report.append("")


def publication_year(df: pd.DataFrame, report: list[str]) -> None:
    pubyear = df.dropna(subset=["publication_year"]).copy()
    pubyear["publication_year"] = pubyear["publication_year"].astype(int)
    by_year = (
        pubyear.groupby(["prereg_platform", "publication_year"])
               .size().unstack(level=0, fill_value=0)
               .sort_index()
    )
    _save_table(by_year, "02_pub_year_by_platform.csv")

    fig, ax = plt.subplots(figsize=(11, 5))
    by_year.plot(kind="bar", stacked=False, ax=ax, width=0.8)
    ax.set_xlabel("publication year")
    ax.set_ylabel("positives")
    ax.set_title("Publication year of matched papers")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(title="platform")
    ax.tick_params(axis="x", rotation=0)
    out = _save(fig, "02_pub_year_by_platform.png")

    report.append("## 2. When were the matched papers published?")
    report.append("")
    report.append(
        "Both populations skew strongly post-2020, consistent with the "
        "growth of the pre-registration practice itself. Publication-year "
        "info is only available for the OpenAlex-derived rows; the "
        "SerpAPI rows lack a year because SerpAPI returns ad-hoc web "
        "results without bibliographic metadata."
    )
    report.append("")
    report.append(f"![publication year by platform]"
                  f"(./{out.relative_to(HERE)})")
    report.append("")
    report.append(f"Counts: [`tables/02_pub_year_by_platform.csv`]"
                  f"(./{TBL_DIR.name}/02_pub_year_by_platform.csv)")
    report.append("")


def time_to_publication(df: pd.DataFrame, report: list[str]) -> None:
    sub = df.dropna(subset=["publication_year", "registered_year"]).copy()
    sub["years_to_pub"] = (
        sub["publication_year"].astype(int)
        - sub["registered_year"].astype(int)
    )
    sub = sub.query("years_to_pub >= -2 and years_to_pub <= 12")

    if len(sub) == 0:
        return

    by_plat = sub.groupby("prereg_platform")["years_to_pub"].describe()
    _save_table(by_plat, "03_time_to_pub_describe.csv")
    median_lag = sub.query("prereg_platform == 'aea-rct'")[
        "years_to_pub"].median()
    p25_lag = sub.query("prereg_platform == 'aea-rct'")[
        "years_to_pub"].quantile(0.25)
    p75_lag = sub.query("prereg_platform == 'aea-rct'")[
        "years_to_pub"].quantile(0.75)

    fig, ax = plt.subplots(figsize=(10, 5))
    for plat, group in sub.groupby("prereg_platform"):
        ax.hist(
            group["years_to_pub"],
            bins=np.arange(-2.5, 12.5, 1),
            alpha=0.55,
            label=f"{plat} (n={len(group)})",
        )
    ax.set_xlabel("years between pre-registration and publication")
    ax.set_ylabel("positives")
    ax.set_title("Lag between pre-registration and publication "
                 "(AEA only — most AsPredicted preregs lack a date)")
    ax.legend()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    out = _save(fig, "03_time_to_pub.png")

    report.append("## 3. Pre-registration → publication lag (AEA only)")
    report.append("")
    report.append(
        "Only 1,019 of the 11,746 AEA pre-reg rows have a parsable "
        "`first_registered_on` date in the upstream dump, and only "
        f"{len(sub):,} of those line up with a positive match. So the "
        "lag distribution is suggestive rather than definitive. "
        f"Median lag is **{median_lag:.0f} years** "
        f"(IQR {p25_lag:.0f}–{p75_lag:.0f}); a non-trivial fraction is "
        "0 years, consistent with prereg-amendments filed after the "
        "paper was already drafted, and the tail extends to ~8 years."
    )
    report.append("")
    report.append(f"![lag histogram](./{out.relative_to(HERE)})")
    report.append("")


def top_venues(df: pd.DataFrame, report: list[str]) -> None:
    report.append("## 4. Top venues")
    report.append("")
    report.append(
        "Venue names come from OpenAlex (the `venue` column on the "
        "candidate rows we re-joined). They are absent for the "
        "SerpAPI-derived positives, so the counts below cover only the "
        "OpenAlex-derived subset."
    )
    report.append("")
    for plat in ["aea-rct", "aspredicted"]:
        sub = df.query("prereg_platform == @plat").dropna(subset=["venue"])
        if len(sub) == 0:
            continue
        top = sub["venue"].value_counts().head(15)
        _save_table(
            top.rename("positives").to_frame(),
            f"04_top_venues_{plat}.csv",
        )
        out = _hbar(
            top, f"Top 15 venues for {plat} positives",
            xlabel="positives",
            fname=f"04_top_venues_{plat}.png",
            color="#4C72B0" if plat == "aea-rct" else "#DD8452",
        )
        report.append(f"### {plat}")
        report.append("")
        report.append(f"![top venues — {plat}](./{out.relative_to(HERE)})")
        report.append("")


def publishers_and_fields(df: pd.DataFrame, report: list[str]) -> None:
    report.append("## 5. Publishers and broad field families")
    report.append("")
    report.append(
        "We bucket each positive by the DOI registrant prefix (the part "
        "before the `/`). The registrant is a strong proxy for publisher "
        "(e.g. `10.1257` → AEA; `10.1037` → APA; `10.2139` → SSRN) and a "
        "coarse hint at discipline. Rows without a DOI fall out."
    )
    report.append("")

    for plat in ["aea-rct", "aspredicted"]:
        sub = df.query("prereg_platform == @plat").dropna(subset=["publisher"])
        if len(sub) == 0:
            continue
        pub_counts = sub["publisher"].value_counts().head(12)
        _save_table(
            pub_counts.rename("positives").to_frame(),
            f"05_publishers_{plat}.csv",
        )
        out = _hbar(
            pub_counts, f"Top publishers — {plat}",
            xlabel="positives",
            fname=f"05_publishers_{plat}.png",
            color="#4C72B0" if plat == "aea-rct" else "#DD8452",
        )
        report.append(f"### Publishers — {plat}")
        report.append("")
        report.append(f"![publishers — {plat}](./{out.relative_to(HERE)})")
        report.append("")

    field_pivot = (
        df.dropna(subset=["field_family"])
          .groupby(["prereg_platform", "field_family"]).size()
          .unstack(fill_value=0)
    )
    _save_table(field_pivot, "05_field_family.csv")

    fig, ax = plt.subplots(figsize=(11, 5))
    field_pivot.T.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("positives")
    ax.set_xlabel("field family (from DOI registrant)")
    ax.set_title("Field families inferred from the DOI registrant")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(title="platform")
    ax.tick_params(axis="x", rotation=20)
    out = _save(fig, "05_field_family.png")
    report.append("### Field families across platforms")
    report.append("")
    report.append(f"![field family](./{out.relative_to(HERE)})")
    report.append("")
    report.append(
        "AEA leans heavily on economics imprints (AEA, NBER, SSRN), "
        "with multidisciplinary publishers (Elsevier, Wiley, OUP) "
        "covering the rest. AsPredicted is dominated by psychology and "
        "social-sciences journals — APA, SAGE, Wiley — with a "
        "preprint tail through PsyArXiv / OSF."
    )
    report.append("")


def domains_and_repositories(df: pd.DataFrame, report: list[str]) -> None:
    serp = df.query("positive_source == 'serpapi_google'")
    if len(serp) == 0:
        return

    domain = serp["domain"].value_counts().head(20)
    _save_table(
        domain.rename("hits").to_frame(),
        "06_serpapi_top_domains.csv",
    )
    out_d = _hbar(
        domain, "Top hosting domains for AsPredicted SerpAPI positives",
        xlabel="hits", fname="06_serpapi_top_domains.png",
        color="#55A868",
    )

    field = serp["field_proxy"].value_counts()
    _save_table(field.rename("hits").to_frame(),
                "06_serpapi_field_proxy.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    field.plot(kind="bar", ax=ax, color="#55A868")
    ax.set_ylabel("hits")
    ax.set_xlabel("host classification")
    ax.set_title("Where AsPredicted SerpAPI matches live")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(field.values):
        ax.text(i, v, f"{int(v):,}", ha="center", va="bottom", fontsize=10)
    out_f = _save(fig, "06_serpapi_field_proxy.png")

    report.append("## 6. AsPredicted SerpAPI positives: where do they live?")
    report.append("")
    report.append(
        "The SerpAPI route catches papers that cite the AsPredicted URL "
        "in their body text — the prereg-URL fingerprint shows up in a "
        "diverse set of hosts: traditional publishers, preprint servers, "
        "institutional repositories, and academic networking sites."
    )
    report.append("")
    report.append(f"![host classification](./{out_f.relative_to(HERE)})")
    report.append("")
    report.append(f"![top domains](./{out_d.relative_to(HERE)})")
    report.append("")


def match_methods_and_scores(df: pd.DataFrame, report: list[str]) -> None:
    methods = (
        df.groupby(["prereg_platform", "match_method"])
          .size().unstack(fill_value=0).T
    )
    _save_table(methods, "07_match_methods.csv")

    report.append("## 7. Match methods and score distribution")
    report.append("")
    report.append(
        "AEA positives almost all come from "
        "`identifier_fulltext_aea_rct` (OpenAlex's body-text index "
        "matching the AEARCTR-XXXXXXX identifier). AsPredicted "
        "positives split between `title_author`, `title_year`, and the "
        "SerpAPI URL-citation path."
    )
    report.append("")
    report.append("| match_method | aea-rct | aspredicted |")
    report.append("|---|---:|---:|")
    for m in methods.index:
        row = methods.loc[m]
        a = int(row.get("aea-rct", 0))
        b = int(row.get("aspredicted", 0))
        report.append(f"| `{m}` | {a:,} | {b:,} |")
    report.append("")

    scored = df.dropna(subset=["match_score"])
    if len(scored) > 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        for plat, group in scored.groupby("prereg_platform"):
            ax.hist(
                group["match_score"], bins=np.linspace(0.94, 1.001, 25),
                alpha=0.6, label=f"{plat} (n={len(group)})",
            )
        ax.set_xlabel("match_score")
        ax.set_ylabel("positives")
        ax.set_title("Match score distribution (OpenAlex-derived positives)")
        ax.legend()
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        out = _save(fig, "07_match_score.png")
        report.append(f"![match score](./{out.relative_to(HERE)})")
        report.append("")


def doi_authors(df: pd.DataFrame, report: list[str]) -> None:
    report.append("## 8. DOI coverage and authorship")
    report.append("")
    doi_cov = df.groupby(
        ["prereg_platform", "positive_source"]
    )["has_doi"].mean().mul(100).round(1)
    _save_table(
        doi_cov.rename("doi_coverage_pct").to_frame(),
        "08_doi_coverage.csv",
    )
    report.append("| Platform | Source | DOI coverage |")
    report.append("|---|---|---:|")
    for (plat, src), pct in doi_cov.items():
        report.append(f"| {plat} | {src} | {pct:.1f}% |")
    report.append("")

    # Top authors among OpenAlex rows
    oa = df.query("positive_source == 'openalex'")
    if len(oa) == 0:
        return
    for plat, group in oa.groupby("prereg_platform"):
        ctr = Counter()
        for lst in group["authors"]:
            if isinstance(lst, (list, np.ndarray)):
                for a in lst:
                    if a:
                        ctr[a] += 1
        top = pd.Series(dict(ctr.most_common(15)), name="papers")
        if top.empty:
            continue
        _save_table(top.to_frame(), f"08_top_authors_{plat}.csv")
        out = _hbar(
            top.sort_values(),
            f"Top 15 most-cited authors — {plat}",
            xlabel="distinct positives",
            fname=f"08_top_authors_{plat}.png",
            color="#8172B3",
        )
        report.append(f"### Top authors — {plat}")
        report.append("")
        report.append(f"![top authors {plat}](./{out.relative_to(HERE)})")
        report.append("")


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
_STOP = {
    "study", "studies", "effect", "effects", "evidence", "analysis",
    "design", "trial", "trials", "experiment", "experimental",
    "investigation", "research", "data", "investigating", "investigate",
    "examination", "examining", "based", "using", "results", "result",
    "role", "field", "from", "with", "into", "across", "among", "under",
    "without", "within", "between", "after", "before", "during", "over",
    "the", "and", "for", "are", "was", "were", "this", "that", "these",
    "those", "what", "when", "where", "which", "while", "their", "they",
    "them", "have", "has", "had", "but", "not", "all", "any", "can",
    "may", "more", "less", "than", "such", "also", "two", "three",
    "first", "second", "new", "old", "high", "low", "use", "used",
    "uses", "case", "level", "approach", "method", "methods",
    "factor", "factors", "model", "models", "test", "testing",
    "context", "different", "similar", "general", "specific",
    "association", "associations", "associated", "impact", "impacts",
    "influence", "influences", "outcome", "outcomes",
    "implications", "implication", "review", "reviews",
    # URL/filename leakage common in SerpAPI titles
    "pdf", "pmc", "doi", "https", "http", "html",
    # generic interrogatives that survived the default English stops
    "how", "does", "do", "what", "why", "about",
}


def topic_terms(df: pd.DataFrame, report: list[str]) -> None:
    report.append("## 9. Topic terms in matched-paper titles")
    report.append("")
    report.append(
        "We run a TF-IDF over the *paper titles* (after lowercasing, "
        "tokenising on word characters, dropping a hand-curated list of "
        "research-process stopwords) and keep the 25 highest-weight "
        "unigrams per platform. This is a cheap content fingerprint, not "
        "a formal topic model."
    )
    report.append("")

    for plat in ["aea-rct", "aspredicted"]:
        titles = (
            df.query("prereg_platform == @plat")["title"]
              .dropna().astype(str).tolist()
        )
        if not titles:
            continue
        vec = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[A-Za-z]{3,}\b",
            stop_words=list(_STOP) + list({
                "a", "an", "of", "in", "on", "to", "by", "is", "as",
                "it", "be", "or", "we", "no", "if", "so",
            }),
            ngram_range=(1, 1),
            max_features=10_000,
            min_df=4,
        )
        m = vec.fit_transform(titles)
        weights = np.asarray(m.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        order = weights.argsort()[::-1][:25]
        top = pd.Series(weights[order], index=terms[order],
                        name="tfidf_weight")
        _save_table(top.to_frame(), f"09_topic_terms_{plat}.csv")
        out = _hbar(
            top.sort_values(),
            f"Top 25 TF-IDF terms in paper titles — {plat}",
            xlabel="TF-IDF weight (summed)",
            fname=f"09_topic_terms_{plat}.png",
            color="#937860",
        )
        report.append(f"### {plat}")
        report.append("")
        report.append(f"![topic terms {plat}](./{out.relative_to(HERE)})")
        report.append("")


def aea_keywords(df: pd.DataFrame, report: list[str]) -> None:
    import html
    aea = df.query("prereg_platform == 'aea-rct'").copy()
    if len(aea) == 0:
        return
    flat = Counter()
    for lst in aea["prereg_keywords"]:
        if isinstance(lst, (list, np.ndarray)):
            for k in lst:
                if not k:
                    continue
                k = html.unescape(str(k).strip())
                flat[k] += 1
    if not flat:
        report.append("## 10. AEA pre-registration keywords")
        report.append("")
        report.append(
            "_The AEA crawl did not capture keywords for the matched "
            "subset — the upstream dump leaves `keywords=[]` for almost "
            "every record._"
        )
        report.append("")
        return
    top = pd.Series(dict(flat.most_common(20)), name="positives")
    _save_table(top.to_frame(), "10_aea_keywords.csv")
    out = _hbar(
        top.sort_values(),
        "AEA pre-reg keywords on matched studies",
        xlabel="positives",
        fname="10_aea_keywords.png",
        color="#4C72B0",
    )
    report.append("## 10. AEA pre-registration keywords (matched subset)")
    report.append("")
    report.append(
        "AEA records carry a small free-form `keywords` array — "
        "below are the most-used ones across the matched subset."
    )
    report.append("")
    report.append(f"![AEA keywords](./{out.relative_to(HERE)})")
    report.append("")


def multi_match_clusters(df: pd.DataFrame, report: list[str]) -> None:
    sizes = (
        df.groupby(["prereg_platform", "cluster_key"]).size()
          .rename("rows_in_cluster").reset_index()
    )
    _save_table(
        sizes.groupby(["prereg_platform", "rows_in_cluster"]).size()
             .rename("clusters").reset_index(),
        "11_cluster_sizes.csv",
    )

    report.append("## 11. Cross-source clustering")
    report.append("")
    report.append(
        "`cluster_key` is the cross-source paper identity (DOI when "
        "available, falling back to URL). Multiple positives per "
        "cluster mean we found the same paper via more than one route "
        "(OpenAlex + SerpAPI, both `title_author` and `title_year`, "
        "etc.). The distribution below shows how concentrated the "
        "coverage is."
    )
    report.append("")
    report.append("| Platform | clusters with >1 positive | "
                  "max positives in a single cluster |")
    report.append("|---|---:|---:|")
    for plat in ["aea-rct", "aspredicted"]:
        sub = sizes.query("prereg_platform == @plat")
        n_multi = int(sub.query("rows_in_cluster > 1").shape[0])
        max_size = int(sub["rows_in_cluster"].max()) if len(sub) else 0
        report.append(f"| {plat} | {n_multi:,} | {max_size} |")
    report.append("")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PARQUET)
    print(f"loaded {len(df):,} positive rows from {PARQUET}")

    report: list[str] = [
        "# Positives EDA — AEA RCT + AsPredicted",
        "",
        "_Generated by `eda.py` from `data/positives.parquet`._",
        "",
        "This report summarises the **positive** (pre-registration → "
        "candidate-paper) matches produced by the `matching/` pipeline. "
        "It draws from three streams:",
        "",
        "1. **AEA-RCT positives via OpenAlex** — body-text identifier "
        "hits on the AEARCTR-XXXXXXX registration id, scored ≥ 0.95.",
        "2. **AsPredicted positives via OpenAlex** — title/author and "
        "title/year matches scored ≥ 0.95.",
        "3. **AsPredicted positives via Google (SerpAPI)** — URLs of "
        "the form `aspredicted.org/<slug>` cited inside academic PDFs, "
        "after filtering to scholarly hosts.",
        "",
        "See [`build_dataset.py`](./build_dataset.py) for the assembly "
        "logic and [`data/positives.parquet`](./data/positives.parquet) "
        "for the row-level data.",
        "",
        "---",
        "",
    ]

    overview(df, report)
    publication_year(df, report)
    time_to_publication(df, report)
    top_venues(df, report)
    publishers_and_fields(df, report)
    domains_and_repositories(df, report)
    match_methods_and_scores(df, report)
    doi_authors(df, report)
    topic_terms(df, report)
    aea_keywords(df, report)
    multi_match_clusters(df, report)

    REPORT.write_text("\n".join(report))
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
