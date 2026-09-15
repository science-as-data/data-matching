"""Embed PDF abstract / results / chunks with MiniLM.

Writes three flat (vec, index) pairs under EDA/data/embeddings/:

  pdf_abstract.npy + pdf_abstract_index.parquet   (one row per work)
  pdf_results.npy  + pdf_results_index.parquet    (only works with a
                                                   detectable Results section)
  pdf_chunks.npy   + pdf_chunks_index.parquet     (multiple rows per work)

Vectors are L2-normalised so cosine sim is the dot product. Reads
EDA/data/pdf_corpus.parquet built by `build_pdf_corpus.py`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


HERE = Path(__file__).resolve().parent
CORPUS = HERE / "data" / "pdf_corpus.parquet"
OUT = HERE / "data" / "embeddings"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 64


def _encode(model, texts: list[str]) -> np.ndarray:
    t0 = time.time()
    vec = model.encode(
        texts,
        batch_size=BATCH,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    dt = time.time() - t0
    print(f"  encoded {len(texts):,} texts in {dt:.1f}s "
          f"({1000 * dt / max(len(texts),1):.1f} ms/text)")
    return vec.astype(np.float32)


def main() -> None:
    print(f"loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_parquet(CORPUS)
    print(f"corpus: {len(df):,} works")
    OUT.mkdir(parents=True, exist_ok=True)

    # Abstracts
    print("\nembedding abstracts...")
    abs_idx = df[["work_id", "n_pages", "n_chars"]].copy()
    abs_vec = _encode(model, df["abstract"].fillna("").tolist())
    np.save(OUT / "pdf_abstract.npy", abs_vec)
    abs_idx.to_parquet(OUT / "pdf_abstract_index.parquet", index=False)

    # Results sections (only those that exist)
    print("\nembedding results sections...")
    res_df = df[df["results_section"].str.len() > 50].reset_index(drop=True)
    res_vec = _encode(model, res_df["results_section"].tolist())
    np.save(OUT / "pdf_results.npy", res_vec)
    res_df[["work_id"]].to_parquet(
        OUT / "pdf_results_index.parquet", index=False
    )
    print(f"  {len(res_df):,} works with a results section")

    # Chunks (flattened)
    print("\nembedding chunked fulltext...")
    flat_texts: list[str] = []
    flat_index: list[dict] = []
    for _, row in df.iterrows():
        wid = row["work_id"]
        chunks = row["chunks"]
        # `chunks` round-trips from parquet as a numpy array; coerce.
        if chunks is None:
            chunks = []
        elif hasattr(chunks, "tolist"):
            chunks = chunks.tolist()
        for ci, ch in enumerate(chunks):
            if not isinstance(ch, str) or len(ch) < 50:
                continue
            flat_texts.append(ch)
            flat_index.append({"work_id": wid, "chunk_idx": ci})
    chunk_vec = _encode(model, flat_texts)
    np.save(OUT / "pdf_chunks.npy", chunk_vec)
    pd.DataFrame(flat_index).to_parquet(
        OUT / "pdf_chunks_index.parquet", index=False
    )
    print(f"  {len(flat_texts):,} chunks total "
          f"({len(flat_texts) / max(len(df),1):.1f} per work)")


if __name__ == "__main__":
    main()
