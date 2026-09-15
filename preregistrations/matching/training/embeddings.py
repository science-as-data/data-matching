"""Sentence-transformer embedding helper with a disk cache.

Cache key: SHA256 of the input text. Cached value: numpy float32 vector.
Reused across runs so feature extraction is idempotent and re-running is cheap.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(os.getenv("EMBED_CACHE_DIR", "data/training/embed_cache"))


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_path(text: str) -> Path:
    k = _key(text)
    # shard by first 2 chars to avoid one giant dir
    return CACHE_DIR / k[:2] / f"{k}.npy"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def encode(self, texts: Iterable[str], batch_size: int = 32) -> list[np.ndarray]:
        texts = list(texts)
        out: list[Optional[np.ndarray]] = [None] * len(texts)
        to_compute: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            t = (t or "").strip()
            if not t:
                # zero vector for empty
                out[i] = np.zeros(self.model.get_sentence_embedding_dimension(), dtype=np.float32)
                continue
            cp = _cache_path(t)
            if cp.exists():
                out[i] = np.load(cp)
            else:
                to_compute.append((i, t))
        # Batch-encode uncached
        if to_compute:
            indices = [i for i, _ in to_compute]
            payload = [t for _, t in to_compute]
            vecs = self.model.encode(
                payload, batch_size=batch_size, show_progress_bar=False,
                convert_to_numpy=True, normalize_embeddings=True,
            ).astype(np.float32)
            for (i, t), v in zip(to_compute, vecs):
                out[i] = v
                cp = _cache_path(t)
                cp.parent.mkdir(parents=True, exist_ok=True)
                np.save(cp, v)
        return [v for v in out if v is not None]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Both vectors are unit-normalized by SentenceTransformer; cosine == dot."""
    return float(np.dot(a, b))
