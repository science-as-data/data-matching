"""Build a date-stamped pre-registration corpus for the temporal analyses.

Output: EDA/data/prereg_corpus.parquet with columns:
  - prereg_platform : 'aea-rct' | 'aspredicted'
  - prereg_id
  - created_at      : pd.Timestamp (the pre-registration date)
  - year, year_quarter, year_month
  - text            : the canonical free-text claim (AEA abstract;
                      AsPredicted hypothesis [+ dependent_variable])
  - text_len        : raw char length of `text`
  - title           : prereg title where available

Sources:
  - AEA: matching/data/aea_rct_full.jsonl (~11k rows; only ~1k carry a
    parseable date — we keep only those).
  - AsPredicted: Postgres table `aspredicted_registrations` (25k rows
    with created_date covering 2016-01 → 2026-02). Connects to
    postgresql:///aspredicted.

We truncate text to MAX_CHARS before writing to keep MiniLM under its
256-token effective window (truncation is applied again at embed time
to be safe).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AEA_FULL = ROOT / "matching" / "data" / "aea_rct_full.jsonl"
OUT = Path(__file__).resolve().parent / "data" / "prereg_corpus.parquet"

MAX_CHARS = 1500  # ~ MiniLM 256-token window


def _iter_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_aea() -> pd.DataFrame:
    rows = []
    for r in _iter_jsonl(AEA_FULL):
        text = (r.get("abstract") or "").strip()
        if not text:
            continue
        rows.append({
            "prereg_platform": "aea-rct",
            "prereg_id": r.get("id"),
            "created_at_raw": r.get("first_registered_on"),
            "title": r.get("title"),
            "text": text[:MAX_CHARS],
        })
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at_raw"], errors="coerce")
    n_dated = df["created_at"].notna().sum()
    print(f"  AEA: {len(df):,} with abstract; {n_dated:,} with parseable date")
    # Keep undated rows too — the PDF alignment analysis needs them
    # (most AEA preregs in the upstream dump have no date). Time-series
    # analyses downstream filter out rows where created_at is NaT.
    return df.reset_index(drop=True)


def load_aspredicted() -> pd.DataFrame:
    import psycopg
    rows = []
    with psycopg.connect("postgresql:///aspredicted") as conn:
        with conn.cursor() as cur:
            cur.execute("""
                select id, title, created_date, hypothesis, dependent_variable
                from aspredicted_registrations
                where created_date is not null
                  and hypothesis is not null
                  and length(hypothesis) >= 30
            """)
            for rid, title, cd, hyp, dv in cur.fetchall():
                base = (hyp or "").strip()
                if dv:
                    # tack on DV; the joint paragraph is a richer "claim".
                    base = f"{base}\n\nDV: {dv.strip()}"
                rows.append({
                    "prereg_platform": "aspredicted",
                    "prereg_id": rid,
                    "created_at_raw": cd,
                    "title": title,
                    "text": base[:MAX_CHARS],
                })
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at_raw"], errors="coerce")
    df = df.dropna(subset=["created_at"]).reset_index(drop=True)
    print(f"  AsPredicted: {len(df):,} rows from Postgres")
    return df


def main() -> None:
    print("loading AEA...")
    aea = load_aea()
    print("loading AsPredicted from PG...")
    asp = load_aspredicted()

    df = pd.concat([aea, asp], ignore_index=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=False)
    df["created_at"] = df["created_at"].dt.tz_localize(None)
    df["text_len"] = df["text"].str.len()
    df["year"] = df["created_at"].dt.year
    df["year_quarter"] = df["created_at"].dt.to_period("Q").astype(str)
    df["year_month"] = df["created_at"].dt.to_period("M").astype(str)
    df = df[
        [
            "prereg_platform", "prereg_id", "created_at",
            "year", "year_quarter", "year_month",
            "title", "text", "text_len",
        ]
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    print(f"\nwrote {len(df):,} rows to {OUT}")
    print("rows per platform per year:")
    print(df.groupby(["prereg_platform", "year"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
