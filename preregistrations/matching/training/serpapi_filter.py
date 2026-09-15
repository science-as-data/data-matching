"""Filter SerpAPI probe output into clean (prereg, candidate_paper) labels.

Input: JSONL from training.serpapi_probe (one row per prereg with up to N
organic results).

Pipeline:
  1. Drop self-links (aspredicted.org/<slug>.pdf) -- the prereg page indexed,
     not a citing paper.
  2. Keep hits in academic / preprint / institutional repository / PDF domains.
  3. For short slugs (<=5 chars), require an additional confirmation:
     - the result title is non-trivially long (>30 chars), OR
     - the title's MiniLM embedding has cosine >= 0.25 with the prereg's
       title+abstract embedding (mitigates OCR collisions like "vu3u3" hitting
       a 1990s DTIC corrosion report).

Output: a labeled-pairs JSONL compatible with the existing training pipeline.
For each accepted result we emit:
  {prereg_platform: 'aspredicted', prereg_id, source: 'serpapi_google',
   source_paper_id: <hash of url>, label: 1,
   url, title, snippet, position, doi (extracted from URL if possible)}

The output can be merged into the training labels alongside the existing
OpenAlex-derived positives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse


ACADEMIC_HINTS = (
    ".edu", ".ac.", "nih.gov", "nasa.gov", "arxiv.org", "biorxiv.org",
    "sportrxiv.org", "medrxiv.org", "psyarxiv", "osf.io",
    "researchgate", "academia.edu",
    "springer", "elsevier", "wiley", "sciencedirect", "plos", "frontiersin",
    "pubmed", "pmc.ncbi.nlm.nih.gov", "jstor", "sage", "tandfonline", "mdpi",
    "apa.org", "informs.org", "oup.com", "cambridge.org", "nature.com",
    "science.org", "pnas.org", "ssrn", "nber",
)

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)


def classify_link(link: str) -> str:
    """Return one of: 'self', 'academic', 'pdf_other', 'web_other'."""
    if not link:
        return "web_other"
    netloc = urlparse(link).netloc.lower().replace("www.", "")
    if "aspredicted.org" in netloc:
        return "self"
    if any(h in netloc for h in ACADEMIC_HINTS):
        return "academic"
    if link.lower().endswith(".pdf"):
        return "pdf_other"
    if "github.io" in netloc:
        return "pdf_other"  # treat lab pages as pdf_other
    return "web_other"


def extract_doi(*texts: str) -> Optional[str]:
    for t in texts:
        if not t:
            continue
        # Look in URL first (most reliable when present)
        m = DOI_RE.search(t)
        if m:
            doi = m.group(0).rstrip(".,)?;:")
            return doi.lower()
    return None


def url_hash(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def filter_probe(
    probe_path: Path,
    out_path: Path,
    short_slug_threshold: int = 5,
    semantic_sim_threshold: float = 0.25,
    use_semantic: bool = True,
) -> dict:
    rows = [json.loads(line) for line in probe_path.open("r", encoding="utf-8") if line.strip()]

    # Optional semantic-similarity gate for short-slug results.
    embedder = None
    prereg_vecs: dict[str, "np.ndarray"] = {}  # type: ignore
    if use_semantic:
        try:
            from .embeddings import Embedder, cosine_sim
            embedder = Embedder()
        except Exception:
            embedder = None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    short_slug_rejected = 0
    accepted_per_prereg: dict[str, int] = {}
    domain_counts: dict[str, int] = {}

    # Optional prereg metadata for semantic gate
    asp_records: dict[str, dict] = {}
    if embedder is not None:
        # Resolve prereg titles/abstracts via the loader used in feature
        # extraction. Skip if unavailable.
        try:
            from .extract_features import load_asp_preregs
            prereg_ids = [r["id"] for r in rows]
            asp_records = load_asp_preregs(prereg_ids)
        except Exception:
            asp_records = {}

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            slug = r["id"]
            results = r.get("results") or []
            slug_short = len(slug) <= short_slug_threshold
            prereg_vec = None
            if embedder is not None and slug in asp_records and slug_short:
                rec = asp_records[slug]
                ptext = (rec.get("title", "") + " " + rec.get("abstract", "")).strip()
                if ptext:
                    prereg_vec = embedder.encode_one(ptext)

            for hit in results:
                kind = classify_link(hit.get("link") or "")
                if kind in ("self", "web_other"):
                    continue
                # Short-slug confirmation gate
                if slug_short:
                    title = (hit.get("title") or "").strip()
                    if len(title) <= 30:
                        short_slug_rejected += 1
                        continue
                    if embedder is not None and prereg_vec is not None:
                        from .embeddings import cosine_sim
                        cand_vec = embedder.encode_one(title + " " + (hit.get("snippet") or ""))
                        if cosine_sim(prereg_vec, cand_vec) < semantic_sim_threshold:
                            short_slug_rejected += 1
                            continue

                url = hit.get("link")
                doi = extract_doi(url, hit.get("snippet") or "")
                row = {
                    "prereg_platform": "aspredicted",
                    "prereg_id": slug,
                    "source": "serpapi_google",
                    "source_paper_id": url_hash(url),
                    "label": 1,
                    "url": url,
                    "title": hit.get("title"),
                    "snippet": hit.get("snippet"),
                    "position": hit.get("position"),
                    "doi": doi,
                    "domain": urlparse(url).netloc.replace("www.", ""),
                    "hit_kind": kind,
                }
                f.write(json.dumps(row) + "\n")
                written += 1
                accepted_per_prereg[slug] = accepted_per_prereg.get(slug, 0) + 1
                domain_counts[row["domain"]] = domain_counts.get(row["domain"], 0) + 1

    summary = {
        "input_preregs": len(rows),
        "preregs_with_useful_hit": len(accepted_per_prereg),
        "total_useful_hits_kept": written,
        "short_slug_rejected": short_slug_rejected,
        "top_domains": sorted(domain_counts.items(), key=lambda x: -x[1])[:15],
        "out": str(out_path),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, type=Path,
                    help="JSONL from training.serpapi_probe")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output JSONL of accepted (prereg, paper) positives")
    ap.add_argument("--short-slug-threshold", type=int, default=5)
    ap.add_argument("--semantic-sim-threshold", type=float, default=0.25)
    ap.add_argument("--no-semantic", action="store_true",
                    help="Skip the embedding-based gate for short slugs")
    args = ap.parse_args()
    s = filter_probe(args.probe, args.out,
                     short_slug_threshold=args.short_slug_threshold,
                     semantic_sim_threshold=args.semantic_sim_threshold,
                     use_semantic=not args.no_semantic)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
