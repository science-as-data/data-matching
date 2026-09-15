"""Stage 4: apply a trained classifier as an offline re-ranker.

Reads a match-batch candidate JSONL, fetches the metadata needed to
recompute features (prereg from AEA JSONL or AsPredicted PG, candidate
abstract from local OpenAlex PG), runs the classifier, and writes a new
JSONL with `match_probability` added to each row.

This keeps the existing rule-based `dedupe.score()` untouched -- the
classifier is a *new* signal alongside `match_score`, not a replacement.
Downstream consumers can choose which to use.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from training.embeddings import Embedder, cosine_sim
from training.extract_features import (
    load_aea_preregs, load_asp_preregs, load_candidates,
)
from training.heartbeat import Heartbeat, log_event
from training.train_classifier import FEATURES


def score_jsonl(
    candidates_path: Path,
    model_path: Path,
    aea_jsonl: Path,
    out_path: Path,
    log_path: Path,
    asp_dsn: str = "postgresql:///aspredicted",
    oa_dsn: str = "postgresql:///openalex",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict:
    import joblib

    hb = Heartbeat("classifier_score", log_path, interval_sec=900)
    hb.start()
    t0 = time.time()
    summary = {}
    try:
        bundle = joblib.load(model_path)
        model = bundle["model"]
        features = bundle["features"]
        assert features == FEATURES, f"feature schema drift: {features} vs {FEATURES}"
        hb.tick({"stage": "loaded_model", "trained_at": bundle.get("trained_at")})

        rows: list[dict] = []
        with candidates_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        hb.tick({"stage": "loaded_rows", "n_rows": len(rows)})

        aea_ids = {r["prereg_id"] for r in rows if r["prereg_platform"] == "aea-rct"}
        asp_ids = {r["prereg_id"] for r in rows if r["prereg_platform"] == "aspredicted"}
        cand_ids = {r["source_paper_id"] for r in rows if r.get("source_paper_id")}

        aea_records = load_aea_preregs(aea_jsonl) if aea_ids else {}
        aea_records = {k: v for k, v in aea_records.items() if k in aea_ids}
        asp_records = load_asp_preregs(asp_ids, dsn=asp_dsn) if asp_ids else {}
        candidates = load_candidates(cand_ids, dsn=oa_dsn)
        hb.tick({"stage": "loaded_metadata",
                 "aea": len(aea_records), "asp": len(asp_records),
                 "candidates": len(candidates)})

        embedder = Embedder(model_name=embedding_model)
        prereg_texts = {}
        for k in aea_ids:
            rec = aea_records.get(k)
            if rec:
                prereg_texts[("aea-rct", k)] = (rec["title"] + " " + rec["abstract"]).strip()
        for k in asp_ids:
            rec = asp_records.get(k)
            if rec:
                prereg_texts[("aspredicted", k)] = (rec["title"] + " " + rec["abstract"]).strip()
        cand_texts = {pid: (c["title"] + " " + c["abstract"]).strip()
                      for pid, c in candidates.items()}

        all_texts = list(set(list(prereg_texts.values()) + list(cand_texts.values())))
        hb.tick({"stage": "encoding", "n_texts": len(all_texts)})
        text_to_vec = {}
        BATCH = 64
        for i in range(0, len(all_texts), BATCH):
            batch = all_texts[i:i + BATCH]
            vecs = embedder.encode(batch, batch_size=BATCH)
            for t, v in zip(batch, vecs):
                text_to_vec[t] = v
            hb.tick({"stage": "encoding", "done": i + len(batch), "total": len(all_texts)})

        # Build feature matrix in the original row order.
        X_rows = []
        skipped = 0
        for r in rows:
            platform = r["prereg_platform"]
            prereg = (aea_records if platform == "aea-rct" else asp_records).get(r["prereg_id"])
            cand = candidates.get(r.get("source_paper_id"))
            if not (prereg and cand):
                X_rows.append(None)
                skipped += 1
                continue
            sc = r.get("score_components") or {}
            year_diff = None
            if prereg.get("year") and cand.get("year"):
                year_diff = int(cand["year"]) - int(prereg["year"])
            ptext = prereg_texts.get((platform, r["prereg_id"]), "")
            ctext = cand_texts.get(r.get("source_paper_id"), "")
            sim = cosine_sim(text_to_vec[ptext], text_to_vec[ctext]) if (ptext and ctext) else 0.0
            X_rows.append({
                "title_sim": float(sc.get("title_sim", 0.0)),
                "author_overlap": float(sc.get("author_overlap", 0.0)),
                "has_author_overlap": 1 if "author_overlap" in sc else 0,
                "year_ok": float(sc.get("year_ok", 0.5)),
                "identifier_hit": float(sc.get("identifier_hit", 0.0)),
                "year_diff": year_diff if year_diff is not None else 999,
                "year_diff_known": 0 if year_diff is None else 1,
                "has_doi": 1 if cand.get("doi") else 0,
                "abstract_semantic_sim": float(sim),
                "is_aea": 1 if platform == "aea-rct" else 0,
                "is_aspredicted": 1 if platform == "aspredicted" else 0,
                "is_fulltext_method": 1 if "fulltext" in (r.get("match_method") or "") else 0,
                "is_title_method": 1 if "title" in (r.get("match_method") or "") else 0,
                "match_score": float(r.get("match_score", 0.0)),
            })

        # Predict.
        valid_idx = [i for i, x in enumerate(X_rows) if x is not None]
        if valid_idx:
            X = np.array([[X_rows[i][k] for k in FEATURES] for i in valid_idx], dtype=np.float32)
            probs = model.predict_proba(X)[:, 1]
        else:
            probs = np.array([], dtype=np.float32)
        prob_lookup = {valid_idx[i]: float(probs[i]) for i in range(len(valid_idx))}

        # Write enriched JSONL.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                r2 = dict(r)
                r2["match_probability"] = prob_lookup.get(i)
                f.write(json.dumps(r2) + "\n")

        summary = {
            "candidates_in": len(rows),
            "scored": len(valid_idx),
            "skipped_missing_metadata": skipped,
            "model": str(model_path),
            "out": str(out_path),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        log_event(log_path, "summary", **summary)
    finally:
        hb.stop({"stage": "done", **summary})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, type=Path,
                    help="match-batch candidate JSONL to re-rank")
    ap.add_argument("--model", required=True, type=Path,
                    help=".joblib classifier produced by train_classifier.py")
    ap.add_argument("--aea-jsonl", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path,
                    help="Output JSONL with `match_probability` field added")
    ap.add_argument("--log", type=Path, default=Path("training/logs/classifier_score.log"))
    ap.add_argument("--asp-dsn", default="postgresql:///aspredicted")
    ap.add_argument("--oa-dsn", default="postgresql:///openalex")
    args = ap.parse_args()
    s = score_jsonl(args.candidates, args.model, args.aea_jsonl, args.out, args.log,
                    asp_dsn=args.asp_dsn, oa_dsn=args.oa_dsn)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
