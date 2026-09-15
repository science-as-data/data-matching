"""Assemble the canonical positives dataset for EDA.

Combines three sources into a single tidy parquet:

  1. AEA-RCT positives -- from `matching/data/training/labels.jsonl`
     (rows where label==1 and prereg_platform=='aea-rct'). These are
     OpenAlex matches scored via `identifier_fulltext_aea_rct` >= 0.95
     and carry rich bibliographic metadata (title, authors, year, DOI).

  2. AsPredicted OpenAlex positives -- same labels.jsonl, but
     prereg_platform=='aspredicted' and method in {title_author, title_year}.
     248 high-confidence rows with full bibliographic metadata.

  3. AsPredicted SerpAPI positives -- from
     `matching/data/training/serpapi_positives_all.jsonl` (2,462 rows).
     These are Google-derived high-confidence positives carrying URL +
     snippet + domain + DOI-from-url; they lack publication_year and
     venue. They cover a much larger population than the OpenAlex path.

Optional enrichments:
  - For AEA, joins `matching/data/aea_rct_full.jsonl` on prereg_id to
    add `first_registered_on` (→ registered_year) and `keywords` for
    time-to-publication and topic analysis.
  - For all rows, derives `field_proxy` from venue + domain via simple
    heuristics (publisher, repo, preprint, institutional, society, etc.)
    and extracts a DOI registrant (the prefix after `10.`) for AEA-RCT
    self-citations (10.1257/rct.*) and for general journal counting.

Output: EDA/data/positives.parquet
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "matching" / "data" / "training" / "labels.jsonl"
SERPAPI_POS = ROOT / "matching" / "data" / "training" / "serpapi_positives_all.jsonl"
AEA_FULL = ROOT / "matching" / "data" / "aea_rct_full.jsonl"
AEA_CAND = ROOT / "matching" / "data" / "run_aea_full" / "aea-rct_candidates_20260516_210553.jsonl"
ASP_CAND = ROOT / "matching" / "data" / "run_aspredicted_full" / "aspredicted_candidates_20260517_143300.jsonl"
OUT = Path(__file__).resolve().parent / "data" / "positives.parquet"


# DOI registrant prefix → (publisher, broad field family).
# Field family is intentionally coarse and used only as a venue-derived hint.
DOI_REGISTRY: dict[str, tuple[str, str]] = {
    "10.1257": ("AEA", "economics"),
    "10.3386": ("NBER", "economics"),
    "10.2139": ("SSRN", "preprint/working-paper"),
    "10.1016": ("Elsevier", "multidisciplinary"),
    "10.1093": ("Oxford University Press", "multidisciplinary"),
    "10.1038": ("Nature Publishing", "multidisciplinary"),
    "10.1126": ("Science/AAAS", "multidisciplinary"),
    "10.1073": ("PNAS", "multidisciplinary"),
    "10.1037": ("APA", "psychology"),
    "10.1177": ("SAGE", "social sciences"),
    "10.1111": ("Wiley", "multidisciplinary"),
    "10.1002": ("Wiley", "multidisciplinary"),
    "10.1080": ("Taylor & Francis", "multidisciplinary"),
    "10.1007": ("Springer", "multidisciplinary"),
    "10.1017": ("Cambridge University Press", "multidisciplinary"),
    "10.1371": ("PLOS", "life sciences"),
    "10.1186": ("BMC/Springer", "life sciences"),
    "10.3758": ("Psychonomic Society", "psychology"),
    "10.31234": ("PsyArXiv", "preprint/working-paper"),
    "10.31235": ("SocArXiv", "preprint/working-paper"),
    "10.48550": ("arXiv", "preprint/working-paper"),
    "10.17605": ("OSF", "preprint/working-paper"),
    "10.1162": ("MIT Press", "social sciences"),
    "10.18235": ("IDB", "economics"),
    "10.1086": ("Univ. of Chicago Press", "social sciences"),
    "10.2202": ("De Gruyter", "social sciences"),
    "10.1287": ("INFORMS", "management"),
    "10.1146": ("Annual Reviews", "multidisciplinary"),
    "10.1001": ("JAMA Network", "medicine"),
    "10.1056": ("NEJM", "medicine"),
    "10.1136": ("BMJ", "medicine"),
    "10.4159": ("Harvard University Press", "social sciences"),
    "10.1257": ("AEA", "economics"),
}


def _registrant_publisher(prefix: str | None) -> str | None:
    if not prefix:
        return None
    return DOI_REGISTRY.get(prefix, (None, None))[0]


def _registrant_field(prefix: str | None) -> str | None:
    if not prefix:
        return None
    return DOI_REGISTRY.get(prefix, (None, None))[1]


DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)


def _iter_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _extract_doi(*texts: str) -> str | None:
    for t in texts:
        if not t:
            continue
        m = DOI_RE.search(t)
        if m:
            return m.group(0).rstrip(".,)?;:").lower()
    return None


def _doi_registrant(doi) -> str | None:
    if not isinstance(doi, str) or not doi:
        return None
    parts = doi.split("/", 1)
    if not parts or not parts[0].startswith("10."):
        return None
    return parts[0]


# Domain → field_proxy buckets. Order matters; first match wins.
DOMAIN_BUCKETS: list[tuple[str, str]] = [
    ("arxiv.org", "preprint"),
    ("biorxiv.org", "preprint"),
    ("medrxiv.org", "preprint"),
    ("psyarxiv", "preprint"),
    ("sportrxiv", "preprint"),
    ("osf.io", "preprint"),
    ("papers.ssrn.com", "preprint"),
    ("ssrn.com", "preprint"),
    ("nber.org", "preprint"),
    ("pmc.ncbi.nlm.nih.gov", "publisher"),
    ("pubmed", "publisher"),
    ("sciencedirect.com", "publisher"),
    ("springer", "publisher"),
    ("link.springer.com", "publisher"),
    ("wiley", "publisher"),
    ("onlinelibrary.wiley.com", "publisher"),
    ("nature.com", "publisher"),
    ("science.org", "publisher"),
    ("pnas.org", "publisher"),
    ("plos.org", "publisher"),
    ("plos", "publisher"),
    ("frontiersin.org", "publisher"),
    ("frontiersin", "publisher"),
    ("tandfonline.com", "publisher"),
    ("journals.sagepub.com", "publisher"),
    ("sage", "publisher"),
    ("apa.org", "publisher"),
    ("psycnet.apa.org", "publisher"),
    ("cambridge.org", "publisher"),
    ("oup.com", "publisher"),
    ("academic.oup.com", "publisher"),
    ("mdpi", "publisher"),
    ("jstor.org", "publisher"),
    ("informs.org", "publisher"),
    ("ieee.org", "publisher"),
    ("acm.org", "publisher"),
    ("researchgate.net", "researchgate"),
    ("academia.edu", "academia_edu"),
    (".edu", "institutional"),
    (".ac.", "institutional"),
    ("nih.gov", "government"),
    ("nasa.gov", "government"),
]


def _domain_field(domain) -> str:
    if not isinstance(domain, str) or not domain:
        return "unknown"
    d = domain.lower().replace("www.", "")
    for needle, bucket in DOMAIN_BUCKETS:
        if needle in d:
            return bucket
    if d.endswith(".pdf"):
        return "pdf_other"
    return "web_other"


def _domain_from_url(url: str | None) -> str | None:
    if not url:
        return None
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return None


def load_labels_positives() -> pd.DataFrame:
    rows = []
    for r in _iter_jsonl(LABELS):
        if r.get("label") != 1:
            continue
        rows.append({
            "prereg_platform": r["prereg_platform"],
            "prereg_id": r["prereg_id"],
            "positive_source": "openalex",
            "source": r.get("source"),
            "source_paper_id": r.get("source_paper_id"),
            "doi": (r.get("doi") or "").lower() or None,
            "title": r.get("title"),
            "authors": r.get("authors") or [],
            "publication_year": r.get("publication_year"),
            "venue": r.get("venue"),
            "match_method": r.get("match_method"),
            "match_score": r.get("match_score"),
            "cluster_key": r.get("cluster_key"),
            "url": r.get("paper_url"),
            "snippet": None,
            "domain": _domain_from_url(r.get("paper_url")),
            "position": None,
        })
    return pd.DataFrame(rows)


def load_serpapi_positives() -> pd.DataFrame:
    rows = []
    for r in _iter_jsonl(SERPAPI_POS):
        url = r.get("url")
        doi = r.get("doi") or _extract_doi(url or "", r.get("snippet") or "")
        rows.append({
            "prereg_platform": r["prereg_platform"],
            "prereg_id": r["prereg_id"],
            "positive_source": "serpapi_google",
            "source": r.get("source"),
            "source_paper_id": r.get("source_paper_id"),
            "doi": (doi or "").lower() or None,
            "title": r.get("title"),
            "authors": [],
            "publication_year": None,
            "venue": None,
            "match_method": "serpapi_url_hit",
            "match_score": None,
            "cluster_key": f"doi:{doi.lower()}" if doi else f"url:{url}",
            "url": url,
            "snippet": r.get("snippet"),
            "domain": r.get("domain") or _domain_from_url(url),
            "position": r.get("position"),
        })
    return pd.DataFrame(rows)


def load_candidate_venues() -> pd.DataFrame:
    """Join venue + pdf_url from the original candidate dumps.

    labels.jsonl drops the venue field, so we re-fetch it from the
    per-platform candidate jsonls keyed by (platform, prereg_id,
    source, source_paper_id).
    """
    rows = []
    for path in (AEA_CAND, ASP_CAND):
        if not path.exists():
            continue
        for r in _iter_jsonl(path):
            rows.append({
                "prereg_platform": r.get("prereg_platform"),
                "prereg_id": r.get("prereg_id"),
                "source": r.get("source"),
                "source_paper_id": r.get("source_paper_id"),
                "venue_oa": r.get("venue"),
                "pdf_url": r.get("pdf_url"),
            })
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(
        subset=["prereg_platform", "prereg_id", "source", "source_paper_id"]
    )
    return df


def load_aea_full() -> pd.DataFrame:
    rows = []
    for r in _iter_jsonl(AEA_FULL):
        rows.append({
            "prereg_id": r.get("id"),
            "prereg_title": r.get("title"),
            "prereg_abstract": r.get("abstract"),
            "principal_investigators": r.get("principal_investigators"),
            "first_registered_on": r.get("first_registered_on"),
            "prereg_keywords": r.get("keywords") or [],
        })
    df = pd.DataFrame(rows)
    df["registered_year"] = pd.to_datetime(
        df["first_registered_on"], errors="coerce"
    ).dt.year.astype("Int64")
    # Collapse duplicate prereg_ids (a handful exist in the source dump):
    # keep the earliest registered_year per id, drop the rest.
    df = (
        df.sort_values("registered_year", na_position="last")
          .drop_duplicates(subset=["prereg_id"], keep="first")
          .reset_index(drop=True)
    )
    return df


def build() -> pd.DataFrame:
    print(f"reading labels positives from {LABELS}")
    lab = load_labels_positives()
    print(f"  loaded {len(lab):,} rows ({lab.prereg_platform.value_counts().to_dict()})")

    print(f"reading serpapi positives from {SERPAPI_POS}")
    serp = load_serpapi_positives()
    print(f"  loaded {len(serp):,} rows")

    pos = pd.concat([lab, serp], ignore_index=True)

    print("re-loading venues from the candidate dumps "
          "(labels.jsonl drops them)")
    cand = load_candidate_venues()
    print(f"  loaded {len(cand):,} candidate rows with venue")
    pos = pos.merge(
        cand, how="left",
        on=["prereg_platform", "prereg_id", "source", "source_paper_id"],
    )
    # Promote venue_oa into the venue column when present.
    pos["venue"] = pos["venue"].where(pos["venue"].notna(), pos["venue_oa"])
    pos = pos.drop(columns=["venue_oa"])

    print(f"reading AEA prereg metadata from {AEA_FULL}")
    aea = load_aea_full()
    print(f"  loaded {len(aea):,} prereg rows; "
          f"{aea['registered_year'].notna().sum():,} with parsable date")

    # Left-join AEA prereg metadata onto positives (only AEA rows pick up cols).
    pos = pos.merge(
        aea, how="left",
        left_on=["prereg_id"], right_on=["prereg_id"], validate="m:1",
    )

    # Derived fields.
    pos["domain"] = pos.apply(
        lambda r: r["domain"] if r["domain"]
        else _domain_from_url(r["url"]),
        axis=1,
    )
    pos["field_proxy"] = pos["domain"].map(_domain_field)
    pos["doi_registrant"] = pos["doi"].map(_doi_registrant)
    pos["publisher"] = pos["doi_registrant"].map(_registrant_publisher)
    pos["field_family"] = pos["doi_registrant"].map(_registrant_field)
    pos["has_doi"] = pos["doi"].notna()
    pos["n_authors"] = pos["authors"].map(
        lambda xs: len(xs) if isinstance(xs, list) else 0
    )
    pos["years_to_pub"] = (
        pos["publication_year"].astype("Float64")
        - pos["registered_year"].astype("Float64")
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pos.to_parquet(OUT, index=False)
    print(f"wrote {len(pos):,} rows to {OUT}")

    # Quick summary
    print("\n=== Summary ===")
    print(pos.groupby(["prereg_platform", "positive_source"]).size().to_string())
    print(f"\nunique prereg_ids covered: "
          f"{pos.groupby('prereg_platform')['prereg_id'].nunique().to_dict()}")
    print(f"unique cluster_keys: "
          f"{pos.groupby('prereg_platform')['cluster_key'].nunique().to_dict()}")

    return pos


if __name__ == "__main__":
    build()
