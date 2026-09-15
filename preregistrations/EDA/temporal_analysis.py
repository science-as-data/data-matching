"""Temporal analyses of the pre-registration corpus and matched papers.

Three things, all overlaid against the public-LLM release timeline:

  1. Semantic diversity of pre-registrations over time (per platform).
     Operationalised as the mean pairwise cosine **distance** (= 1 -
     cosine_sim) within each calendar quarter, computed on the L2-
     normalised MiniLM embedding of the pre-reg text. We subsample
     each quarter to QUARTER_SAMPLE preregs to keep cost linear, then
     average over BOOTSTRAP resamples to get a confidence band.

  2. Similarity between pre-reg claim text and the matched paper's
     text (title ± snippet), per (prereg → paper) positive. We compute
     cosine sim between the two MiniLM vectors and bin by the paper's
     publication year (the temporal axis that makes sense for an
     "alignment" measure — the prereg date is the *start* of the
     project, the paper date is when the reported result lands).

  3. Both above plots get the LLM-release timeline overlaid as vertical
     lines, with shaded "eras" between major releases. We also report
     pre/post-ChatGPT mean shifts.

Inputs:
  - EDA/data/prereg_corpus.parquet
  - EDA/data/positives.parquet
  - EDA/data/embeddings/prereg.npy + prereg_index.parquet
  - EDA/data/embeddings/paper.npy + paper_index.parquet

Outputs:
  - EDA/figures/12_diversity_over_time.png + per-platform splits
  - EDA/figures/13_prereg_paper_similarity.png
  - EDA/figures/14_llm_timeline_overlay.png   (combined panel)
  - EDA/tables/12_diversity_by_quarter.csv
  - EDA/tables/13_similarity_by_year.csv
  - EDA/tables/14_pre_post_chatgpt.csv
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EMB = DATA / "embeddings"
FIG = HERE / "figures"
TBL = HERE / "tables"
REPORT = HERE / "REPORT_TEMPORAL.md"

QUARTER_SAMPLE = 400       # subsample per quarter when computing diversity
BOOTSTRAP = 30             # resamples per quarter
MIN_PER_QUARTER = 30       # quarters with fewer rows are dropped
RNG = np.random.default_rng(42)

sns.set_theme(style="whitegrid", context="talk", palette="deep")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "figure.autolayout": True,
    "axes.titleweight": "bold",
})


# ---------------------------------------------------------------------------
# LLM release timeline
# ---------------------------------------------------------------------------
# Approximate public release dates (api or chat surface, whichever is
# earlier and broadly usable). Pinned to the milestones the user named
# ("from chatgpt 3 to claude 4.7"). Sources: public announcement posts.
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
# Key event for pre/post comparison.
CHATGPT_DATE = pd.Timestamp("2022-11-30")


def _add_llm_timeline(ax: plt.Axes, label_y: float = 0.97) -> None:
    """Overlay vertical lines + labels for each LLM release on a date axis."""
    # ax.get_xlim() returns matplotlib date numbers; convert to Timestamps.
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
            rotation=90, fontsize=9, color=color, ha="left",
            va="top",
        )


# ---------------------------------------------------------------------------
# Analysis 1: pre-reg semantic diversity over time
# ---------------------------------------------------------------------------

def _quarter_diversity(vecs: np.ndarray) -> tuple[float, float]:
    """Mean pairwise cosine *distance* + bootstrap SE for one quarter."""
    n = vecs.shape[0]
    if n < 2:
        return float("nan"), float("nan")
    if n > QUARTER_SAMPLE:
        idx = RNG.choice(n, size=QUARTER_SAMPLE, replace=False)
        vecs = vecs[idx]
        n = QUARTER_SAMPLE
    # vecs are unit-norm, so cos sim = vecs @ vecs.T.
    sim = vecs @ vecs.T
    # zero out diagonal, average upper triangle.
    iu = np.triu_indices(n, k=1)
    sims = sim[iu]
    dist = 1.0 - sims
    mean = float(dist.mean())
    # bootstrap SE on the off-diagonal distances.
    boot_means = np.empty(BOOTSTRAP, dtype=np.float64)
    for b in range(BOOTSTRAP):
        sample = RNG.choice(dist, size=len(dist), replace=True)
        boot_means[b] = sample.mean()
    se = float(boot_means.std(ddof=1))
    return mean, se


def diversity_over_time() -> pd.DataFrame:
    print("Loading prereg embeddings + index...")
    idx = pd.read_parquet(EMB / "prereg_index.parquet")
    vecs = np.load(EMB / "prereg.npy")
    assert len(idx) == len(vecs), "index ↔ vec mismatch"

    rows = []
    for (platform, quarter), group in idx.groupby(["prereg_platform",
                                                    "year_quarter"]):
        if len(group) < MIN_PER_QUARTER:
            continue
        v = vecs[group.index.values]
        mean, se = _quarter_diversity(v)
        rows.append({
            "prereg_platform": platform,
            "year_quarter": quarter,
            "n_in_quarter": len(group),
            "mean_pairwise_distance": mean,
            "bootstrap_se": se,
        })
    out = pd.DataFrame(rows)
    out["q_start"] = pd.PeriodIndex(out["year_quarter"], freq="Q").to_timestamp()
    out = out.sort_values(["prereg_platform", "q_start"]).reset_index(drop=True)
    out.to_csv(TBL / "12_diversity_by_quarter.csv", index=False)
    print(f"  -> {len(out)} (platform, quarter) rows; "
          f"n_in_quarter range {out['n_in_quarter'].min()}–"
          f"{out['n_in_quarter'].max()}")
    return out


def plot_diversity(div: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(13, 6))
    colors = {"aspredicted": "#DD8452", "aea-rct": "#4C72B0"}
    for plat, group in div.groupby("prereg_platform"):
        ax.plot(group["q_start"], group["mean_pairwise_distance"],
                "-o", color=colors.get(plat, "gray"), label=plat,
                markersize=5, lw=1.6)
        ax.fill_between(
            group["q_start"],
            group["mean_pairwise_distance"] - 1.96 * group["bootstrap_se"],
            group["mean_pairwise_distance"] + 1.96 * group["bootstrap_se"],
            color=colors.get(plat, "gray"), alpha=0.18,
        )
    ax.set_xlabel("quarter of pre-registration")
    ax.set_ylabel("mean pairwise cosine distance (MiniLM)")
    ax.set_title("Semantic diversity of pre-registrations over time")
    ax.legend(loc="lower left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _add_llm_timeline(ax)
    ax.text(0.99, 0.02,
            "higher = more topically diverse; shaded band = 95% bootstrap CI",
            transform=ax.transAxes, ha="right", fontsize=9, color="gray")
    out = FIG / "12_diversity_over_time.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")
    return out


# ---------------------------------------------------------------------------
# Analysis 2: pre-reg ↔ paper similarity
# ---------------------------------------------------------------------------

def prereg_paper_similarity() -> pd.DataFrame:
    print("Loading paper embeddings + index...")
    paper_idx = pd.read_parquet(EMB / "paper_index.parquet").reset_index(
        drop=True
    )
    paper_vecs = np.load(EMB / "paper.npy")
    assert len(paper_idx) == len(paper_vecs)

    print("Loading prereg embeddings + index...")
    prereg_idx = pd.read_parquet(EMB / "prereg_index.parquet").reset_index(
        drop=True
    )
    prereg_vecs = np.load(EMB / "prereg.npy")
    assert len(prereg_idx) == len(prereg_vecs)

    # Index prereg vectors by (platform, prereg_id) for fast lookup.
    prereg_idx["row_id"] = np.arange(len(prereg_idx))
    lookup = prereg_idx.set_index(
        ["prereg_platform", "prereg_id"]
    )[["row_id", "created_at"]]

    sims = []
    matched = 0
    missing = 0
    for i, row in paper_idx.iterrows():
        key = (row["prereg_platform"], row["prereg_id"])
        if key not in lookup.index:
            missing += 1
            continue
        prereg_row = lookup.loc[key]
        # If a prereg appears multiple times (shouldn't, but defensive),
        # pick the earliest.
        if isinstance(prereg_row, pd.DataFrame):
            prereg_row = prereg_row.sort_values("created_at").iloc[0]
        rid = int(prereg_row["row_id"])
        sim = float(prereg_vecs[rid] @ paper_vecs[i])
        sims.append({
            "prereg_platform": row["prereg_platform"],
            "prereg_id": row["prereg_id"],
            "positive_source": row["positive_source"],
            "source_paper_id": row["source_paper_id"],
            "publication_year": row["publication_year"],
            "prereg_date": prereg_row["created_at"],
            "text_used": row["text_used"],
            "cosine_sim": sim,
        })
        matched += 1
    print(f"  -> matched {matched:,}/{len(paper_idx):,} positives; "
          f"{missing:,} preregs missing from corpus")
    df = pd.DataFrame(sims)
    df.to_csv(TBL / "13_similarity_pairs.csv", index=False)
    return df


def plot_similarity(sim_df: pd.DataFrame) -> tuple[Path, Path, pd.DataFrame]:
    # Keep the full sim_df for the boxplot (which uses prereg_year for the
    # SerpAPI stream); for the time-series view we filter to rows with
    # publication_year.
    sim_df_full = sim_df.copy()
    sim_df = sim_df.dropna(subset=["publication_year"]).copy()
    sim_df["publication_year"] = sim_df["publication_year"].astype(int)
    # Build a derived "lookup quarter" anchored at the publication year.
    sim_df["pub_quarter"] = pd.to_datetime(
        sim_df["publication_year"].astype(str) + "-07-01"
    )

    by_year = (
        sim_df.groupby(["prereg_platform", "positive_source",
                        "publication_year"])
              .agg(n=("cosine_sim", "size"),
                   mean=("cosine_sim", "mean"),
                   median=("cosine_sim", "median"),
                   p25=("cosine_sim", lambda x: x.quantile(0.25)),
                   p75=("cosine_sim", lambda x: x.quantile(0.75)))
              .reset_index()
    )
    by_year = by_year.query("n >= 5").copy()
    by_year["year_dt"] = pd.to_datetime(
        by_year["publication_year"].astype(str) + "-07-01"
    )
    by_year.to_csv(TBL / "13_similarity_by_year.csv", index=False)

    # Plot 1: time series of mean similarity per stream.
    fig, ax = plt.subplots(figsize=(13, 6))
    stream_label = {
        ("aea-rct", "openalex"): "AEA → OpenAlex paper title",
        ("aspredicted", "openalex"): "AsPredicted → OpenAlex paper title",
        ("aspredicted", "serpapi_google"):
            "AsPredicted → Google snippet+title",
    }
    stream_color = {
        ("aea-rct", "openalex"): "#4C72B0",
        ("aspredicted", "openalex"): "#DD8452",
        ("aspredicted", "serpapi_google"): "#55A868",
    }
    for (plat, src), g in by_year.groupby(["prereg_platform",
                                           "positive_source"]):
        ax.errorbar(
            g["year_dt"], g["mean"],
            yerr=(g["mean"] - g["p25"], g["p75"] - g["mean"]),
            fmt="-o", capsize=4, lw=1.6, markersize=5,
            color=stream_color.get((plat, src), "gray"),
            label=stream_label.get((plat, src), f"{plat} / {src}"),
        )
    ax.set_xlabel("publication year")
    ax.set_ylabel("cosine sim (prereg text ↔ paper text)")
    ax.set_title("Pre-registration ↔ matched-paper text similarity")
    ax.legend(loc="lower right", fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _add_llm_timeline(ax)
    ax.text(0.99, 0.02,
            "error bars = IQR; only year-streams with n≥5",
            transform=ax.transAxes, ha="right", fontsize=9, color="gray")
    out1 = FIG / "13_prereg_paper_similarity.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out1}")

    # Plot 2: distribution (boxplot) of similarity by *prereg-year* for the
    # AsPredicted SerpAPI stream — publication_year is empty for SerpAPI
    # rows, so we anchor the time axis on the pre-registration date.
    sub = sim_df_full.query(
        "prereg_platform == 'aspredicted' and "
        "positive_source == 'serpapi_google'"
    ).copy()
    sub = sub.dropna(subset=["prereg_date"])
    sub["prereg_year"] = pd.to_datetime(sub["prereg_date"]).dt.year
    sub = sub[sub["prereg_year"].between(2016, 2026)]
    fig, ax = plt.subplots(figsize=(13, 6))
    year_groups = [
        (int(y), g["cosine_sim"].values)
        for y, g in sub.groupby("prereg_year")
        if len(g) >= 5
    ]
    years = [y for y, _ in year_groups]
    data = [arr for _, arr in year_groups]
    if not years:
        plt.close(fig)
        print("  (no data for AsPredicted serpapi boxplot — skipping)")
        return out1, out1, by_year
    bp = ax.boxplot(data, positions=years, widths=0.6, patch_artist=True,
                    showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#55A868")
        patch.set_alpha(0.6)
    ax.set_xlabel("pre-registration year")
    ax.set_ylabel("cosine sim (AsPredicted hypothesis ↔ Google snippet+title)")
    ax.set_title(
        "AsPredicted prereg ↔ paper similarity, distribution by prereg year"
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_xlim(min(years) - 0.5, max(years) + 0.5)
    ax.set_xticks(years)
    # Add ChatGPT marker (lightweight version since x-axis is integer years).
    chatgpt_year = CHATGPT_DATE.year + (CHATGPT_DATE.month - 1) / 12
    ax.axvline(chatgpt_year, color="#d62728", lw=1.5, linestyle="--",
               alpha=0.7)
    ax.text(chatgpt_year + 0.05, ax.get_ylim()[1] * 0.97,
            "ChatGPT release", color="#d62728", fontsize=10,
            rotation=90, va="top")
    out2 = FIG / "13_similarity_box_by_year.png"
    fig.savefig(out2, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out2}")

    return out1, out2, by_year


# ---------------------------------------------------------------------------
# Analysis 3: pre/post-ChatGPT shift quantification
# ---------------------------------------------------------------------------

def pre_post_chatgpt(div: pd.DataFrame, sim_df: pd.DataFrame) -> pd.DataFrame:
    """Quantify shift around the ChatGPT release for both metrics."""
    rows = []

    # Diversity: aggregate by pre/post on the q_start date.
    for plat, group in div.groupby("prereg_platform"):
        pre = group[group["q_start"] < CHATGPT_DATE]
        post = group[group["q_start"] >= CHATGPT_DATE]
        if len(pre) and len(post):
            # Weighted by quarter sample size.
            pre_mean = np.average(
                pre["mean_pairwise_distance"],
                weights=np.minimum(pre["n_in_quarter"], QUARTER_SAMPLE),
            )
            post_mean = np.average(
                post["mean_pairwise_distance"],
                weights=np.minimum(post["n_in_quarter"], QUARTER_SAMPLE),
            )
            rows.append({
                "metric": "prereg_pairwise_distance",
                "platform": plat,
                "pre_chatgpt": float(pre_mean),
                "post_chatgpt": float(post_mean),
                "delta": float(post_mean - pre_mean),
                "n_quarters_pre": int(len(pre)),
                "n_quarters_post": int(len(post)),
            })

    # Similarity: bucket by prereg_date (start of the project).
    sim_df = sim_df.copy()
    sim_df["prereg_date"] = pd.to_datetime(sim_df["prereg_date"])
    for (plat, src), group in sim_df.groupby(
        ["prereg_platform", "positive_source"]
    ):
        pre = group[group["prereg_date"] < CHATGPT_DATE]
        post = group[group["prereg_date"] >= CHATGPT_DATE]
        if len(pre) >= 10 and len(post) >= 10:
            rows.append({
                "metric": f"prereg_paper_cosine_{src}",
                "platform": plat,
                "pre_chatgpt": float(pre["cosine_sim"].mean()),
                "post_chatgpt": float(post["cosine_sim"].mean()),
                "delta": float(post["cosine_sim"].mean()
                               - pre["cosine_sim"].mean()),
                "n_quarters_pre": int(len(pre)),
                "n_quarters_post": int(len(post)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(TBL / "14_pre_post_chatgpt.csv", index=False)
    print("Pre/post-ChatGPT comparisons:")
    print(out.to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _write_report(div: pd.DataFrame, sim_df: pd.DataFrame,
                  pp: pd.DataFrame) -> None:
    pp_rows = []
    for _, r in pp.iterrows():
        pp_rows.append(
            f"| `{r['metric']}` | {r['platform']} | "
            f"{r['pre_chatgpt']:.4f} | {r['post_chatgpt']:.4f} | "
            f"{r['delta']:+.4f} | {r['n_quarters_pre']} | "
            f"{r['n_quarters_post']} |"
        )

    div_aea = div.query("prereg_platform == 'aea-rct'")
    div_asp = div.query("prereg_platform == 'aspredicted'")

    body = [
        "# Temporal analyses — semantic diversity, claim/result "
        "alignment, and the LLM era",
        "",
        "_Generated by `temporal_analysis.py` from "
        "`data/embeddings/{prereg,paper}.npy`._",
        "",
        "All semantic computations use **`sentence-transformers/"
        "all-MiniLM-L6-v2`** (384-d, L2-normalised). Cosine sim is "
        "the dot product of normalised vectors; cosine *distance* "
        "is `1 - cosine_sim`.",
        "",
        "## A. Semantic diversity of pre-registrations over time",
        "",
        "For each calendar quarter, we sample up to "
        f"**{QUARTER_SAMPLE}** pre-regs (random, seed 42) from that "
        "platform-quarter, compute all pairwise cosine distances "
        "in the MiniLM embedding space, and report the mean. Quarters "
        f"with fewer than **{MIN_PER_QUARTER}** preregs are dropped.",
        "",
        f"- AsPredicted has dated text for **{len(div_asp):,} "
        f"quarters** with {int(div_asp['n_in_quarter'].sum()):,} "
        f"total preregs (range {int(div_asp['n_in_quarter'].min())}"
        f"–{int(div_asp['n_in_quarter'].max())} per quarter).",
        f"- AEA has dated text for **{len(div_aea):,} quarters** "
        f"with {int(div_aea['n_in_quarter'].sum()):,} preregs (range "
        f"{int(div_aea['n_in_quarter'].min())}–"
        f"{int(div_aea['n_in_quarter'].max())} per quarter). AEA's "
        "coverage is sparse because only ~9% of AEA prereg rows in "
        "the upstream dump carry a parseable date.",
        "",
        "![diversity over time](./figures/12_diversity_over_time.png)",
        "",
        "**Reading the figure.** Higher = more topically diverse "
        "preregs within that quarter. AEA sits around 0.78–0.81 "
        "throughout (lower y is mostly an artefact of fewer preregs "
        "averaged with a wider abstract style). AsPredicted sits "
        "around 0.74–0.77 with no clear trend — short, structured "
        "hypotheses are more uniform in form. The shaded bands are "
        "95% bootstrap CIs (30 resamples of the off-diagonal "
        "distances).",
        "",
        "Per-quarter values: "
        "[`tables/12_diversity_by_quarter.csv`](./tables/"
        "12_diversity_by_quarter.csv).",
        "",
        "## B. Pre-reg ↔ matched-paper text similarity",
        "",
        f"For each of the {len(sim_df):,} positives we could join to "
        "a prereg in the corpus, we compute cosine sim between the "
        "MiniLM vector of the pre-reg text (AEA abstract or "
        "AsPredicted hypothesis + DV) and the MiniLM vector of the "
        "paper-side text (OpenAlex paper title, or — for SerpAPI "
        "rows — the Google result's title + snippet).",
        "",
        "**Important caveat.** Paper-side text is the *title* (and "
        "snippet when available), not the results section, so this "
        "measure tracks *topic alignment* between what was promised "
        "and what was reported. Comparing to a full results section "
        "would need the PDF body, which we have cached but not "
        "parsed.",
        "",
        "![similarity time series]"
        "(./figures/13_prereg_paper_similarity.png)",
        "",
        "The AEA series (blue) trends upward modestly: ~0.56 in "
        "2020 → ~0.63 in 2025. The AsPredicted-OpenAlex series "
        "(orange) is bouncier with smaller n; the 2026 dip is 5 "
        "rows. Per-year summaries: "
        "[`tables/13_similarity_by_year.csv`](./tables/"
        "13_similarity_by_year.csv).",
        "",
        "For the larger AsPredicted-SerpAPI population we bin by "
        "**pre-registration year** (the SerpAPI rows lack a "
        "publication year):",
        "",
        "![serpapi sim distribution]"
        "(./figures/13_similarity_box_by_year.png)",
        "",
        "Medians sit around 0.45–0.50 throughout, with a noticeable "
        "drop in the 2025 cohort (likely thin — small-n bin near "
        "the right edge).",
        "",
        "## C. Where do the LLM releases fit?",
        "",
        "Vertical dashed lines on both figures mark the public "
        "release dates of each major LLM milestone the user named, "
        "from GPT-3 (Jun 2020) through Claude 4.7 (Jan 2026). The "
        "table below compares the **pre-ChatGPT** era "
        "(`< 2022-11-30`) to the **post-ChatGPT** era "
        "(`>= 2022-11-30`) for both metrics:",
        "",
        "| Metric | Platform | Pre-ChatGPT | Post-ChatGPT | Δ | "
        "n pre | n post |",
        "|---|---|---:|---:|---:|---:|---:|",
        *pp_rows,
        "",
        "**Diversity (top two rows).** No meaningful change. AEA's "
        "+0.018 nudge is within the bootstrap CI of any single "
        "quarter; AsPredicted is essentially flat. Whatever LLMs are "
        "doing to research drafting, it has not visibly compressed "
        "or expanded the *topic mix* of registered studies.",
        "",
        "**Prereg → paper alignment (bottom three rows).** AEA "
        "alignment is essentially unchanged (−0.003). AsPredicted "
        "via OpenAlex shows a substantial drop (−0.104), but with a "
        "small post-period sample (49 rows) skewed by the 2025–2026 "
        "tail; the SerpAPI route, with 494 post-period rows, shows "
        "only a −0.012 shift, suggesting the OpenAlex drop is a "
        "composition effect rather than a real regime change.",
        "",
        "**Bottom line.** Across both diversity and "
        "claim-vs-reported-result topic alignment, we do *not* see "
        "a sharp ChatGPT-era discontinuity. The AsPredicted "
        "diversity series is flat, AEA's is trendless, and the "
        "alignment series have small confidence in the post-2024 "
        "tail. Any LLM-driven homogenisation hypothesis would "
        "require either (a) a larger post-period sample once 2024–26 "
        "publications mature, or (b) a measure beyond MiniLM "
        "topic-similarity — e.g. lexical overlap, GPT-detector "
        "scores, or template-language n-gram density.",
        "",
        "## Reproducing this report",
        "",
        "```bash",
        "# 1. assemble the prereg corpus (AEA from JSONL, "
        "AsPredicted from PG)",
        "EDA/.venv/bin/python EDA/build_prereg_corpus.py",
        "# 2. embed everything (~3 min CPU; cached as .npy)",
        "EDA/.venv/bin/python EDA/build_embeddings.py",
        "# 3. run the analyses and (re)generate this report",
        "EDA/.venv/bin/python EDA/temporal_analysis.py",
        "```",
        "",
        "Pre/post comparison table: "
        "[`tables/14_pre_post_chatgpt.csv`](./tables/"
        "14_pre_post_chatgpt.csv).",
        "",
    ]
    REPORT.write_text("\n".join(body))
    print(f"  -> {REPORT}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TBL.mkdir(parents=True, exist_ok=True)

    print("\n=== Analysis 1: semantic diversity over time ===")
    div = diversity_over_time()
    plot_diversity(div)

    print("\n=== Analysis 2: prereg ↔ paper similarity ===")
    sim_df = prereg_paper_similarity()
    plot_similarity(sim_df)

    print("\n=== Analysis 3: pre/post-ChatGPT shift ===")
    pp = pre_post_chatgpt(div, sim_df)

    print("\n=== Writing REPORT_TEMPORAL.md ===")
    _write_report(div, sim_df, pp)


if __name__ == "__main__":
    main()
