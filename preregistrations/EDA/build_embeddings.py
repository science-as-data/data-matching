"""Embed pre-reg corpus text and paper-side text for the matched positives.

Outputs (under EDA/data/embeddings/):
  - prereg.npy         : float32 (N_prereg, 384), MiniLM-normalized
  - prereg_index.parquet  : (prereg_platform, prereg_id, created_at, year_quarter)
  - paper.npy          : float32 (N_paper, 384) — one row per positive
  - paper_index.parquet   : (prereg_platform, prereg_id, source,
                             source_paper_id, publication_year, text_used)

Notes:
  - Uses sentence-transformers all-MiniLM-L6-v2 (384-dim, ~80 MB; CPU is
    fine for ~30k items: roughly 3 min total on this machine).
  - Vectors are L2-normalised so cosine sim == dot product.
  - For paper-side text:
      * SerpAPI positives → `title + " — " + snippet` (richer signal)
      * OpenAlex positives → `title` (no abstract cached)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


HERE = Path(__file__).resolve().parent
PREREG = HERE / "data" / "prereg_corpus.parquet"
POSITIVES = HERE / "data" / "positives.parquet"
OUT = HERE / "data" / "embeddings"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 64


def _encode(model, texts: list[str]) -> np.ndarray:
    t0 = time.time()
    vec = model.encode(
        texts,
        batch_size=BATCH,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    dt = time.time() - t0
    print(f"  encoded {len(texts):,} texts in {dt:.1f}s "
          f"({1000 * dt / max(len(texts),1):.1f} ms/text)")
    return vec.astype(np.float32)


def build_prereg_embeddings(model) -> None:
    df = pd.read_parquet(PREREG)
    print(f"prereg corpus: {len(df):,} rows")
    vec = _encode(model, df["text"].tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "prereg.npy", vec)
    idx = df[["prereg_platform", "prereg_id", "created_at",
              "year", "year_quarter", "year_month"]].copy()
    idx.to_parquet(OUT / "prereg_index.parquet", index=False)
    print(f"  wrote prereg.npy ({vec.shape}) + prereg_index.parquet")


def build_paper_embeddings(model) -> None:
    df = pd.read_parquet(POSITIVES)
    print(f"positives: {len(df):,} rows")

    def _safe_str(x) -> str:
        return x.strip() if isinstance(x, str) else ""

    def make_text(row) -> tuple[str, str]:
        title = _safe_str(row.get("title"))
        snippet = _safe_str(row.get("snippet"))
        if snippet:
            return f"{title} — {snippet}", "title+snippet"
        return title, "title"

    pairs = df.apply(make_text, axis=1)
    texts = [p[0] for p in pairs]
    used = [p[1] for p in pairs]
    vec = _encode(model, texts)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "paper.npy", vec)
    idx = df[["prereg_platform", "prereg_id", "positive_source", "source",
              "source_paper_id", "publication_year",
              "cluster_key", "doi", "domain", "field_proxy"]].copy()
    idx["text_used"] = used
    idx.to_parquet(OUT / "paper_index.parquet", index=False)
    print(f"  wrote paper.npy ({vec.shape}) + paper_index.parquet")


def main() -> None:
    print(f"loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    build_prereg_embeddings(model)
    build_paper_embeddings(model)


if __name__ == "__main__":
    main()
