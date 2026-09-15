"""Stage 2: build a feature matrix from labeled (prereg, candidate) pairs.

Inputs
------
* labels.jsonl   (from build_labels.py)
* AEA RCT pre-reg JSONL (data/aea_rct_full.jsonl) -- title, abstract, authors, date
* AsPredicted pre-regs in PG (aspredicted_registrations) -- hypothesis + analyses
* OpenAlex local PG (openalex.works) -- abstract_inverted_index, title, year, doi

Output
------
* features.parquet (or features.jsonl) with one row per pair, columns:
    label, prereg_platform, prereg_id, source, source_paper_id,
    title_sim, author_overlap, year_ok, identifier_hit,
    match_method, match_score, year_diff, has_doi,
    abstract_semantic_sim,
    is_aea, is_aspredicted

The semantic similarity step (~1 min for 20k pairs after warm cache)
emits a heartbeat every 15 min via training.heartbeat.Heartbeat.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

from .heartbeat import Heartbeat, log_event


# --- prereg loaders ----------------------------------------------------------


def load_aea_preregs(path: Path) -> dict[str, dict]:
    """`matching/data/aea_rct_full.jsonl` was produced earlier;
    contains id/title/abstract/principal_investigators/first_registered_on."""
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rid = str(r["id"])
            year = None
            if r.get("first_registered_on"):
                year = int(r["first_registered_on"][:4])
            out[rid] = {
                "title": r.get("title") or "",
                "abstract": r.get("abstract") or "",
                "authors_raw": r.get("principal_investigators") or "",
                "year": year,
            }
    return out


def load_asp_preregs(prereg_ids: Iterable[str], dsn: str = "postgresql:///aspredicted") -> dict[str, dict]:
    """AsPredicted records are in PG; we need hypothesis / dependent_variable /
    analyses as the description-equivalent (no single "abstract" field).
    The matching/iter_postgres only selects 7 columns; this needs more,
    so we query directly here."""
    import psycopg
    out: dict[str, dict] = {}
    ids = list({str(i) for i in prereg_ids})
    if not ids:
        return out
    conn = psycopg.connect(dsn)
    try:
        # Pick the highest-priority row per id, in case multiple wayback snapshots exist.
        sql = """
        SELECT DISTINCT ON (id)
            id, title, authors, created_date,
            hypothesis, dependent_variable, conditions, analyses
        FROM aspredicted_registrations
        WHERE id = ANY(%s)
        ORDER BY id, (source='live') DESC, wayback_timestamp DESC
        """
        with conn.cursor() as cur:
            cur.execute(sql, [ids])
            for row in cur.fetchall():
                rid, title, authors, created, hyp, dv, cond, ana = row
                year = None
                if created:
                    s = str(created)
                    if len(s) >= 4 and s[:4].isdigit():
                        year = int(s[:4])
                description = "\n".join(x for x in (hyp, dv, cond, ana) if x)
                out[str(rid)] = {
                    "title": title or "",
                    "abstract": description,
                    "authors_raw": authors or "",
                    "year": year,
                }
    finally:
        conn.close()
    return out


# --- candidate loader -------------------------------------------------------


def load_candidates(source_paper_ids: Iterable[str], dsn: str = "postgresql:///openalex") -> dict[str, dict]:
    """Look up OpenAlex Works in local PG by id. Returns
    {source_paper_id: {title, abstract, year, doi}}."""
    import psycopg
    ids = {str(i) for i in source_paper_ids if i}
    out: dict[str, dict] = {}
    if not ids:
        return out
    # OpenAlex works.id is the full URL form.
    full_ids = [f"https://openalex.org/{i}" for i in ids]
    conn = psycopg.connect(dsn, options="-c search_path=openalex,public")
    try:
        # Chunk to avoid IN-list bloat; 5000 per batch.
        full_list = list(full_ids)
        for chunk_start in range(0, len(full_list), 5000):
            chunk = full_list[chunk_start:chunk_start + 5000]
            sql = """
            SELECT id, title, display_name, abstract_inverted_index,
                   publication_year, doi
            FROM openalex.works
            WHERE id = ANY(%s)
            """
            with conn.cursor() as cur:
                cur.execute(sql, [chunk])
                for row in cur.fetchall():
                    full_id, title, display_name, inv, year, doi = row
                    paper_id = full_id.rsplit("/", 1)[-1]
                    out[paper_id] = {
                        "title": title or display_name or "",
                        "abstract": _reconstruct_abstract(inv),
                        "year": year,
                        "doi": doi,
                    }
    finally:
        conn.close()
    return out


def _reconstruct_abstract(inv) -> str:
    """OpenAlex abstract_inverted_index is JSONB. psycopg returns dict."""
    if not inv:
        return ""
    if not isinstance(inv, dict):
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inv.items():
        if not isinstance(idxs, list):
            continue
        for i in idxs:
            try:
                positions[int(i)] = word
            except (TypeError, ValueError):
                continue
    if not positions:
        return ""
    return " ".join(positions[i] for i in sorted(positions))


# --- feature extraction ------------------------------------------------------


def extract_features(
    labels_path: Path,
    aea_jsonl: Path,
    out_path: Path,
    log_path: Path,
    asp_dsn: str = "postgresql:///aspredicted",
    oa_dsn: str = "postgresql:///openalex",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict:
    hb = Heartbeat("extract_features", log_path, interval_sec=900)
    hb.start()
    t0 = time.time()
    summary = {}
    try:
        # 1. Read labeled pairs.
        rows: list[dict] = []
        with labels_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        hb.tick({"stage": "loaded_labels", "n_pairs": len(rows)})

        # 2. Resolve unique prereg ids and candidate paper ids.
        aea_ids = {r["prereg_id"] for r in rows if r["prereg_platform"] == "aea-rct"}
        asp_ids = {r["prereg_id"] for r in rows if r["prereg_platform"] == "aspredicted"}
        cand_ids = {r["source_paper_id"] for r in rows if r["source_paper_id"]}
        hb.tick({"stage": "resolved_ids",
                 "n_aea_preregs": len(aea_ids), "n_asp_preregs": len(asp_ids),
                 "n_unique_candidates": len(cand_ids)})

        # 3. Load prereg metadata.
        aea_records = load_aea_preregs(aea_jsonl)
        # Trim to those actually in our labels (saves memory).
        aea_records = {k: v for k, v in aea_records.items() if k in aea_ids}
        asp_records = load_asp_preregs(asp_ids, dsn=asp_dsn)
        hb.tick({"stage": "loaded_preregs",
                 "n_aea_loaded": len(aea_records),
                 "n_asp_loaded": len(asp_records)})

        # 4. Load candidate metadata from local PG OpenAlex.
        candidates = load_candidates(cand_ids, dsn=oa_dsn)
        hb.tick({"stage": "loaded_candidates",
                 "n_candidates_loaded": len(candidates),
                 "n_candidates_missing": len(cand_ids) - len(candidates)})

        # 5. Embed all unique texts (cached).
        from .embeddings import Embedder, cosine_sim
        embedder = Embedder(model_name=embedding_model)

        prereg_texts: dict[tuple[str, str], str] = {}
        for k in aea_ids:
            rec = aea_records.get(k)
            if rec:
                text = (rec["title"] + " " + rec["abstract"]).strip()
                prereg_texts[("aea-rct", k)] = text
        for k in asp_ids:
            rec = asp_records.get(k)
            if rec:
                text = (rec["title"] + " " + rec["abstract"]).strip()
                prereg_texts[("aspredicted", k)] = text

        cand_texts: dict[str, str] = {}
        for pid, c in candidates.items():
            text = (c["title"] + " " + c["abstract"]).strip()
            cand_texts[pid] = text

        all_texts = list(set(list(prereg_texts.values()) + list(cand_texts.values())))
        hb.tick({"stage": "encoding_start", "n_unique_texts": len(all_texts)})
        # Batch-encode in chunks of 64 so the heartbeat thread sees progress.
        text_to_vec: dict[str, "np.ndarray"] = {}
        BATCH = 64
        encoded = 0
        for i in range(0, len(all_texts), BATCH):
            batch = all_texts[i:i + BATCH]
            vecs = embedder.encode(batch, batch_size=BATCH)
            for t, v in zip(batch, vecs):
                text_to_vec[t] = v
            encoded += len(batch)
            hb.tick({"stage": "encoding", "encoded": encoded, "total": len(all_texts)})
        hb.tick({"stage": "encoding_done"})

        # 6. Per-pair feature extraction.
        feature_rows: list[dict] = []
        skipped_no_prereg = 0
        skipped_no_candidate = 0
        for r in rows:
            platform = r["prereg_platform"]
            prereg_id = r["prereg_id"]
            if platform == "aea-rct":
                prereg = aea_records.get(prereg_id)
            else:
                prereg = asp_records.get(prereg_id)
            if not prereg:
                skipped_no_prereg += 1
                continue
            cand = candidates.get(r["source_paper_id"])
            if not cand:
                skipped_no_candidate += 1
                continue

            sc = r.get("score_components") or {}
            title_sim = float(sc.get("title_sim", 0.0))
            author_overlap = float(sc.get("author_overlap", 0.0)) if "author_overlap" in sc else 0.0
            has_author_overlap = 1 if "author_overlap" in sc else 0
            year_ok = float(sc.get("year_ok", 0.5))
            identifier_hit = float(sc.get("identifier_hit", 0.0))

            year_diff = None
            if prereg.get("year") and cand.get("year"):
                year_diff = int(cand["year"]) - int(prereg["year"])
            has_doi = 1 if cand.get("doi") else 0

            ptext = prereg_texts.get((platform, prereg_id), "")
            ctext = cand_texts.get(r["source_paper_id"], "")
            semantic_sim = 0.0
            if ptext and ctext and ptext in text_to_vec and ctext in text_to_vec:
                semantic_sim = cosine_sim(text_to_vec[ptext], text_to_vec[ctext])

            feature_rows.append({
                "label": int(r["label"]),
                "prereg_platform": platform,
                "prereg_id": prereg_id,
                "source": r["source"],
                "source_paper_id": r["source_paper_id"],
                "match_method": r.get("match_method") or "",
                "match_score": float(r.get("match_score", 0.0)),
                "title_sim": title_sim,
                "author_overlap": author_overlap,
                "has_author_overlap": has_author_overlap,
                "year_ok": year_ok,
                "identifier_hit": identifier_hit,
                "year_diff": year_diff if year_diff is not None else 999,
                "year_diff_known": 0 if year_diff is None else 1,
                "has_doi": has_doi,
                "abstract_semantic_sim": float(semantic_sim),
                "is_aea": 1 if platform == "aea-rct" else 0,
                "is_aspredicted": 1 if platform == "aspredicted" else 0,
                "is_fulltext_method": 1 if "fulltext" in (r.get("match_method") or "") else 0,
                "is_title_method": 1 if "title" in (r.get("match_method") or "") else 0,
            })

        # 7. Write parquet (preferred) or jsonl.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import pandas as pd
            df = pd.DataFrame(feature_rows)
            df.to_parquet(out_path, index=False)
            wrote = "parquet"
        except Exception as e:
            # Fallback to JSONL.
            with out_path.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
                for r in feature_rows:
                    f.write(json.dumps(r) + "\n")
            wrote = f"jsonl (parquet fallback: {e})"

        summary = {
            "n_pairs_in": len(rows),
            "n_pairs_out": len(feature_rows),
            "skipped_no_prereg": skipped_no_prereg,
            "skipped_no_candidate": skipped_no_candidate,
            "wrote": wrote,
            "out": str(out_path),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        log_event(log_path, "summary", **summary)
    finally:
        hb.stop({"stage": "done", **summary})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--aea-jsonl", required=True, type=Path,
                    help="data/aea_rct_full.jsonl (pre-reg metadata)")
    ap.add_argument("--asp-dsn", default="postgresql:///aspredicted")
    ap.add_argument("--oa-dsn", default="postgresql:///openalex")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output features.parquet (or .jsonl if parquet not available)")
    ap.add_argument("--log", type=Path, default=Path("training/logs/extract_features.log"))
    ap.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()
    s = extract_features(
        args.labels, args.aea_jsonl, args.out, args.log,
        asp_dsn=args.asp_dsn, oa_dsn=args.oa_dsn,
        embedding_model=args.embedding_model,
    )
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
