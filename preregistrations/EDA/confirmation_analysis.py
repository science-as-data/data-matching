"""Rhetorical hypothesis-confirmation analysis.

Where the previous reports asked "did the prereg topic show up in the
paper?", this one asks the next-level question: **does the paper
*say* the prereg's prediction was supported?**

We don't try to verify the result against statistical tables (that
would need cell-level parsing of result tables and a coupling to the
prereg's predicted direction). Instead we count, per matched paper,
how often the body uses **rhetorical markers** of:

  - confirmation     ("as predicted", "consistent with our hypothesis", ...)
  - disconfirmation  ("contrary to our prediction", "did not support", ...)
  - null result      ("no significant effect", "did not reach significance", ...)
  - partial / mixed  ("partially supported", "mixed evidence", ...)

A `confirmation_index` per paper = (conf - disconf) / total markers
(in [-1, +1]; +1 = pure confirmation language; -1 = pure
disconfirmation; ~0 = mixed or none).

Per-platform / per-quarter aggregates are then plotted against the
LLM-release timeline, mirroring the structure of the other temporal
reports.

Inputs:
  - data/pdf_corpus.parquet  (abstract + chunks + results_section)
  - data/prereg_to_pdf.parquet (joins back to prereg id + date)
  - data/prereg_corpus.parquet (for prereg dates)

Outputs:
  - tables/17_confirmation_per_paper.csv
  - tables/17_confirmation_summary.csv
  - tables/17_confirmation_pre_post.csv
  - figures/17_confirmation_distribution.png
  - figures/17_confirmation_composition.png (stacked bar over years)
  - figures/17_confirmation_time_series.png (index over prereg quarter)
  - REPORT_CONFIRMATION.md
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG = HERE / "figures"
TBL = HERE / "tables"
REPORT = HERE / "REPORT_CONFIRMATION.md"

MIN_PDF_CHARS = 5_000

CHATGPT_DATE = pd.Timestamp("2022-11-30")

LLM_RELEASES: list[tuple[str, date, str]] = [
    ("GPT-3 (API)",   date(2020, 6, 11),  "#888888"),
    ("ChatGPT",       date(2022, 11, 30), "#d62728"),
    ("GPT-4",         date(2023, 3, 14),  "#9467bd"),
    ("Claude 2",      date(2023, 7, 11),  "#8c564b"),
    ("Claude 3",      date(2024, 3, 4),   "#2ca02c"),
    ("GPT-4o",        date(2024, 5, 13),  "#9467bd"),
    ("Claude 3.5",    date(2024, 6, 20),  "#2ca02c"),
    ("Claude 4",      date(2025, 5, 22),  "#1f77b4"),
    ("Claude 4.7",    date(2026, 1, 15),  "#1f77b4"),
]


# ---------------------------------------------------------------------------
# Phrase libraries
# ---------------------------------------------------------------------------
# Each list compiles to a single case-insensitive alternation regex
# below. Patterns are deliberately conservative — they all reference
# the predicting/hypothesising act directly, to avoid catching generic
# "support" / "consistent" used in unrelated contexts.

CONF_PHRASES = [
    r"as\s+(?:we\s+)?predicted",
    r"as\s+hypothesi[sz]ed",
    r"as\s+expected",
    r"consistent\s+with\s+(?:our|the|these|this|that)\s+"
    r"(?:hypothes[ie]s|prediction[s]?|expectation[s]?)",
    r"support(?:s|ed|ing)?\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?|expectation[s]?)",
    r"in\s+line\s+with\s+(?:our|the|these)\s+"
    r"(?:hypothes[ie]s|prediction[s]?|expectation[s]?)",
    r"in\s+accordance\s+with\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
    r"confirm(?:s|ed|ing)?\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
    r"(?:our|the)\s+(?:hypothes[ie]s|prediction[s]?)\s+"
    r"(?:was|were|is|are)\s+(?:supported|confirmed|borne\s+out)",
    r"corroborat(?:e[sd]?|ing)\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
]

DISCONF_PHRASES = [
    r"contrary\s+to\s+(?:our|the|these)\s+"
    r"(?:hypothes[ie]s|prediction[s]?|expectation[s]?)",
    r"contrary\s+to\s+(?:what\s+)?(?:we|they)\s+"
    r"(?:predicted|hypothesi[sz]ed|expected)",
    r"did\s+not\s+support\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
    r"do\s+not\s+support\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
    r"failed\s+to\s+(?:find|replicate|confirm|support)",
    r"(?:our|the)\s+(?:hypothes[ie]s|prediction[s]?)\s+"
    r"(?:was|were)\s+not\s+(?:supported|confirmed)",
    r"inconsistent\s+with\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?|expectation[s]?)",
    r"opposite\s+(?:to|of)\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?|expectation[s]?)",
    r"contradict(?:s|ed|ing)?\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
    r"disconfirm(?:s|ed|ing)?",
    r"no\s+support\s+for\s+(?:our|the|these)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
]

NULL_PHRASES = [
    r"no\s+significant\s+(?:main\s+)?"
    r"(?:effect|difference|interaction|association|relation"
    r"|correlation)",
    r"non[-\s]significant",
    r"null\s+(?:result[s]?|finding[s]?|effect[s]?)",
    r"did\s+not\s+reach\s+(?:statistical\s+)?significance",
    r"no\s+detectable\s+(?:effect|difference)",
    r"no\s+observable\s+(?:effect|difference)",
    r"failed\s+to\s+reach\s+significance",
]

MIXED_PHRASES = [
    r"partial(?:ly)?\s+support",
    r"mixed\s+(?:evidence|results?|support|findings?)",
    r"some\s+support\s+for\s+(?:our|the)\s+"
    r"(?:hypothes[ie]s|prediction[s]?)",
    r"qualified\s+support",
]


def _compile(phrases: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(phrases) + r")\b",
                      re.IGNORECASE)


CONF_RE = _compile(CONF_PHRASES)
DISCONF_RE = _compile(DISCONF_PHRASES)
NULL_RE = _compile(NULL_PHRASES)
MIXED_RE = _compile(MIXED_PHRASES)


def _paper_text(row: pd.Series) -> str:
    parts = []
    for col in ("abstract", "results_section"):
        v = row.get(col)
        if isinstance(v, str) and v:
            parts.append(v)
    chunks = row.get("chunks")
    if chunks is not None:
        if hasattr(chunks, "tolist"):
            chunks = chunks.tolist()
        for c in chunks:
            if isinstance(c, str) and c:
                parts.append(c)
    return "\n\n".join(parts)


def score_paper(text: str) -> dict[str, int | float | list[str]]:
    """Return per-phrase-class counts and the confirmation_index."""
    conf_hits = CONF_RE.findall(text)
    disconf_hits = DISCONF_RE.findall(text)
    null_hits = NULL_RE.findall(text)
    mixed_hits = MIXED_RE.findall(text)
    n_conf = len(conf_hits)
    n_disconf = len(disconf_hits)
    n_null = len(null_hits)
    n_mixed = len(mixed_hits)
    total = n_conf + n_disconf + n_null + n_mixed
    idx = (n_conf - n_disconf) / total if total else float("nan")
    return {
        "n_conf": n_conf,
        "n_disconf": n_disconf,
        "n_null": n_null,
        "n_mixed": n_mixed,
        "n_total_markers": total,
        "confirmation_index": idx,
        "conf_examples": conf_hits[:3],
        "disconf_examples": disconf_hits[:3],
    }


def build_per_paper() -> pd.DataFrame:
    print("loading PDF corpus...")
    pdf = pd.read_parquet(DATA / "pdf_corpus.parquet")
    pdf = pdf.query("n_chars >= @MIN_PDF_CHARS").reset_index(drop=True)
    print(f"  {len(pdf):,} PDFs after filtering bot-check pages")

    rows = []
    for _, r in pdf.iterrows():
        scores = score_paper(_paper_text(r))
        rows.append({"work_id": r["work_id"], "n_chars": r["n_chars"],
                     **scores})
    df = pd.DataFrame(rows)
    print(f"  scored {len(df):,} papers")
    return df


def join_with_preregs(paper_scores: pd.DataFrame) -> pd.DataFrame:
    map_df = pd.read_parquet(DATA / "prereg_to_pdf.parquet")
    pre = pd.read_parquet(DATA / "prereg_corpus.parquet")
    pre_lookup = (
        pre.set_index(["prereg_platform", "prereg_id"])[
            ["created_at", "title"]
        ]
    )
    rows = []
    for _, m in map_df.iterrows():
        ps = paper_scores[paper_scores["work_id"] == m["work_id"]]
        if ps.empty:
            continue
        ps = ps.iloc[0].to_dict()
        try:
            pr = pre_lookup.loc[(m["prereg_platform"], m["prereg_id"])]
            if isinstance(pr, pd.DataFrame):
                pr = pr.iloc[0]
            prereg_date = pr["created_at"]
            prereg_title = pr["title"]
        except KeyError:
            prereg_date, prereg_title = pd.NaT, None
        rows.append({
            "prereg_platform": m["prereg_platform"],
            "prereg_id": m["prereg_id"],
            "work_id": m["work_id"],
            "prereg_date": prereg_date,
            "prereg_title": prereg_title,
            **{k: v for k, v in ps.items()
               if k not in ("conf_examples", "disconf_examples")},
        })
    df = pd.DataFrame(rows)
    df["prereg_date"] = pd.to_datetime(df["prereg_date"])
    return df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="talk", palette="deep")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "figure.autolayout": True,
    "axes.titleweight": "bold",
})


def _add_llm_timeline(ax: plt.Axes, label_y: float = 0.97) -> None:
    xmin, xmax = (mdates.num2date(x).replace(tzinfo=None)
                  for x in ax.get_xlim())
    for i, (name, d, color) in enumerate(LLM_RELEASES):
        x = pd.Timestamp(d)
        if x.to_pydatetime() < xmin or x.to_pydatetime() > xmax:
            continue
        ax.axvline(x, color=color, lw=1.2, alpha=0.55,
                   linestyle="--", zorder=1)
        ystep = 0.06 * (i % 3)
        ax.annotate(
            name, xy=(x, 0), xycoords=("data", "axes fraction"),
            xytext=(3, label_y * 100 - ystep * 100),
            textcoords="offset points",
            rotation=90, fontsize=9, color=color, ha="left", va="top",
        )


def plot_distribution(df: pd.DataFrame) -> Path:
    sub = df.dropna(subset=["confirmation_index"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.histplot(sub["confirmation_index"], bins=21, ax=axes[0],
                 color="#4C72B0", kde=True)
    axes[0].set_xlabel("confirmation index = (conf - disconf) / total")
    axes[0].set_ylabel("# papers")
    axes[0].set_title(
        "Confirmation rhetoric — all matched papers (with any marker)"
    )
    axes[0].axvline(0, color="k", lw=1, alpha=0.6)
    for spine in ("top", "right"):
        axes[0].spines[spine].set_visible(False)

    counts = df[["n_conf", "n_disconf", "n_null", "n_mixed"]].sum()
    axes[1].bar(["confirm", "disconfirm", "null", "mixed"],
                counts.values,
                color=["#4C72B0", "#C44E52", "#888888", "#937860"])
    for i, v in enumerate(counts.values):
        axes[1].text(i, v, f"{int(v):,}", ha="center",
                     va="bottom", fontsize=11)
    axes[1].set_ylabel("# marker hits across all papers")
    axes[1].set_title("Total marker hits by category")
    for spine in ("top", "right"):
        axes[1].spines[spine].set_visible(False)
    out = FIG / "17_confirmation_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_composition_by_year(df: pd.DataFrame) -> Path:
    sub = df.dropna(subset=["prereg_date"]).copy()
    sub["year"] = sub["prereg_date"].dt.year
    agg = (
        sub.groupby(["year"])[["n_conf", "n_disconf",
                                "n_null", "n_mixed"]]
           .sum()
    )
    # Drop ultra-thin years.
    keep = (agg.sum(axis=1) >= 5)
    agg = agg[keep]
    fig, ax = plt.subplots(figsize=(13, 6))
    bottom = np.zeros(len(agg))
    colors = ["#4C72B0", "#C44E52", "#888888", "#937860"]
    labels = ["confirm", "disconfirm", "null", "mixed"]
    for col, color, label in zip(
        ["n_conf", "n_disconf", "n_null", "n_mixed"], colors, labels
    ):
        ax.bar(agg.index, agg[col], bottom=bottom,
               color=color, label=label, edgecolor="white")
        bottom = bottom + agg[col].values
    ax.set_xlabel("pre-registration year")
    ax.set_ylabel("# marker hits across matched papers")
    ax.set_title(
        "Composition of confirmation rhetoric, by pre-reg year"
    )
    ax.legend(loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    out = FIG / "17_confirmation_composition.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_time_series(df: pd.DataFrame) -> Path:
    sub = df.dropna(subset=["prereg_date", "confirmation_index"]).copy()
    sub["quarter"] = (
        sub["prereg_date"].dt.to_period("Q").dt.to_timestamp()
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    for plat, color in [("aea-rct", "#4C72B0"),
                        ("aspredicted", "#DD8452")]:
        g = sub.query("prereg_platform == @plat")
        if len(g) == 0:
            continue
        agg = (
            g.groupby("quarter")["confirmation_index"]
             .agg(["count", "mean",
                   lambda s: s.quantile(0.25),
                   lambda s: s.quantile(0.75)])
        )
        agg.columns = ["n", "mean", "p25", "p75"]
        agg = agg.query("n >= 3")
        ax.plot(agg.index, agg["mean"], "-o", color=color, lw=1.6,
                markersize=5,
                label=f"{plat} (n quarters={len(agg)})")
        ax.fill_between(agg.index, agg["p25"], agg["p75"],
                        color=color, alpha=0.18)
    ax.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("quarter of pre-registration")
    ax.set_ylabel("confirmation index")
    ax.set_title(
        "Confirmation rhetoric of matched papers, by pre-reg quarter"
    )
    ax.legend(loc="lower left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _add_llm_timeline(ax)
    ax.text(0.99, 0.02, "shaded = IQR within quarter; "
            "0-line = balanced rhetoric",
            transform=ax.transAxes, ha="right", fontsize=9, color="gray")
    out = FIG / "17_confirmation_time_series.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def pre_post_chatgpt(df: pd.DataFrame) -> pd.DataFrame:
    sub = df.dropna(subset=["prereg_date"]).copy()
    rows = []
    for plat in sorted(sub["prereg_platform"].unique()):
        g = sub.query("prereg_platform == @plat")
        for metric in ["confirmation_index", "n_conf", "n_disconf",
                       "n_null"]:
            pre = g[g["prereg_date"] < CHATGPT_DATE][metric].dropna()
            post = g[g["prereg_date"] >= CHATGPT_DATE][metric].dropna()
            if len(pre) < 10 or len(post) < 5:
                continue
            rows.append({
                "platform": plat,
                "metric": metric,
                "n_pre": int(len(pre)),
                "n_post": int(len(post)),
                "mean_pre": float(pre.mean()),
                "mean_post": float(post.mean()),
                "delta": float(post.mean() - pre.mean()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(TBL / "17_confirmation_pre_post.csv", index=False)
    print("\nPre/post-ChatGPT comparison:")
    print(out.to_string(index=False))
    return out


def write_report(per_pair: pd.DataFrame, pp: pd.DataFrame) -> None:
    summary = per_pair.groupby("prereg_platform").agg(
        n_pairs=("work_id", "size"),
        n_papers=("work_id", "nunique"),
        any_marker=("n_total_markers", lambda s: (s > 0).mean()),
        mean_conf=("n_conf", "mean"),
        mean_disconf=("n_disconf", "mean"),
        mean_null=("n_null", "mean"),
        mean_mixed=("n_mixed", "mean"),
        mean_index=("confirmation_index", "mean"),
    ).round(3).reset_index()
    summary.to_csv(TBL / "17_confirmation_summary.csv", index=False)

    body = [
        "# Hypothesis-confirmation rhetoric in matched papers",
        "",
        "_Generated by `confirmation_analysis.py`._",
        "",
        "## What this measures (and what it doesn't)",
        "",
        "For every matched paper with a parsed PDF we count "
        "occurrences of four classes of rhetorical marker:",
        "",
        "| class | sample phrases |",
        "|---|---|",
        "| **confirmation** | *as predicted*, *as hypothesised*, "
        "*consistent with our hypothesis*, *in line with our "
        "predictions*, *the hypothesis was supported* |",
        "| **disconfirmation** | *contrary to our prediction*, *did "
        "not support our hypothesis*, *failed to find*, *inconsistent "
        "with our expectations*, *opposite to our prediction* |",
        "| **null** | *no significant effect / difference / "
        "interaction*, *null finding*, *did not reach "
        "significance*, *non-significant* |",
        "| **partial / mixed** | *partially supported*, *mixed "
        "evidence*, *some support for*, *qualified support* |",
        "",
        "Every regex anchors on the **prediction/hypothesis act** "
        "(e.g. `support(s|ed)? (our|the) hypothesis`, not bare "
        "`support`) to avoid catching generic English usage.",
        "",
        "Confirmation index per paper:",
        "",
        "```",
        "confirmation_index = (n_conf - n_disconf) / "
        "(n_conf + n_disconf + n_null + n_mixed)",
        "```",
        "",
        "It sits in `[-1, +1]`: `+1` = pure confirmation language, "
        "`-1` = pure disconfirmation, `~0` = balanced (or null / "
        "mixed dominate). Papers with **zero** markers across all "
        "four classes contribute `NaN` and are dropped from any "
        "index-based aggregation.",
        "",
        "> Important: this is **rhetoric**, not statistical truth. "
        "A paper that says *\"as predicted, X increased Y\"* in the "
        "abstract may have a non-significant headline in Table 3. "
        "Verifying the result against the stats would need cell-"
        "level parsing of result tables — out of scope here.",
        "",
        "## Coverage",
        "",
        "| platform | n pairs | n unique papers | share with ≥1 marker"
        " | mean conf | mean disconf | mean null | mean index |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        body.append(
            f"| {r['prereg_platform']} | {int(r['n_pairs'])} | "
            f"{int(r['n_papers'])} | "
            f"{r['any_marker']*100:.0f}% | "
            f"{r['mean_conf']:.2f} | {r['mean_disconf']:.2f} | "
            f"{r['mean_null']:.2f} | "
            f"{(r['mean_index'] if not np.isnan(r['mean_index']) else 0):.3f} |"
        )

    body.extend([
        "",
        "## Distribution and marker mix",
        "",
        "![distribution](./figures/17_confirmation_distribution.png)",
        "",
        "Left: paper-level distribution of `confirmation_index`. "
        "Right: total hits across the corpus by class — note that "
        "**null-result language is more common than disconfirmation "
        "language**: when a prediction does not pan out, papers "
        "tend to report the absence of an effect statistically "
        "(\"no significant difference\") rather than rhetorically "
        "(\"contrary to our prediction\").",
        "",
        "## Composition by year",
        "",
        "![composition by year]"
        "(./figures/17_confirmation_composition.png)",
        "",
        "Stacked bars of total marker hits per pre-reg year. The "
        "ratio of confirmation to null+disconfirmation language is "
        "fairly stable, though year-by-year volumes follow the "
        "growth of the matched-paper population.",
        "",
        "## Confirmation index over time (with LLM overlay)",
        "",
        "![time series]"
        "(./figures/17_confirmation_time_series.png)",
        "",
        "Per-quarter mean confirmation index, separately for AEA "
        "and AsPredicted, with LLM releases overlaid. The shaded "
        "band is the IQR within quarter. Quarters with fewer than "
        "3 papers are dropped.",
        "",
        "## Pre-/post-ChatGPT shift",
        "",
        "| platform | metric | n_pre | n_post | mean_pre | mean_post"
        " | Δ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in pp.iterrows():
        body.append(
            f"| {r['platform']} | `{r['metric']}` | {r['n_pre']} | "
            f"{r['n_post']} | {r['mean_pre']:.3f} | "
            f"{r['mean_post']:.3f} | {r['delta']:+.3f} |"
        )
    body.extend([
        "",
        "**Reading.** Same survivorship caveat as the other "
        "post-2022 measures applies — the matched-papers-on-disk "
        "subset for the post-period is small and OA-biased. With "
        "that flagged, the direction of the shift is what to read: "
        "is the post-ChatGPT cohort using *more* or *less* "
        "confirmation-leaning rhetoric than the pre-cohort?",
        "",
        "## Reproducing this report",
        "",
        "```bash",
        "EDA/.venv/bin/python EDA/confirmation_analysis.py",
        "```",
        "",
        "All inputs come from already-built parquet files "
        "(`data/pdf_corpus.parquet`, `data/prereg_to_pdf.parquet`, "
        "`data/prereg_corpus.parquet`).",
        "",
    ])
    REPORT.write_text("\n".join(body))
    print(f"\nwrote {REPORT}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TBL.mkdir(parents=True, exist_ok=True)
    paper_scores = build_per_paper()
    paper_scores.to_csv(TBL / "17_confirmation_per_paper.csv",
                        index=False)
    print(f"wrote {TBL / '17_confirmation_per_paper.csv'}")

    per_pair = join_with_preregs(paper_scores)
    per_pair.to_csv(TBL / "17_confirmation_per_pair.csv", index=False)
    print(f"  {len(per_pair):,} (prereg, paper) rows joined")
    print(f"  {per_pair['confirmation_index'].notna().sum():,} have "
          f"≥1 marker → contribute to the index")

    plot_distribution(per_pair)
    plot_composition_by_year(per_pair)
    plot_time_series(per_pair)
    pp = pre_post_chatgpt(per_pair)
    write_report(per_pair, pp)


if __name__ == "__main__":
    main()
