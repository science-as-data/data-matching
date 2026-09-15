"""Scoring + cross-source clustering for `PaperCandidate` lists."""

from __future__ import annotations

import hashlib
from typing import Iterable, Optional

from rapidfuzz import fuzz

from models import MatchMethod, MatchQuery, PaperCandidate
from normalize import author_overlap, normalize_doi, normalize_title, surnames_of_many


CLUSTER_TITLE_THRESHOLD = 92.0
DEFAULT_MIN_SCORE = 0.3


def score(query: MatchQuery, candidate: PaperCandidate) -> None:
    """Populate `match_score` and `score_components` on `candidate` in place."""
    components: dict[str, float] = {}
    qtitle = normalize_title(query.title)
    ctitle = normalize_title(candidate.title)
    title_sim = (fuzz.token_set_ratio(qtitle, ctitle) / 100.0) if qtitle and ctitle else 0.0
    components["title_sim"] = round(title_sim, 4)

    if query.authors:
        overlap = author_overlap(query.authors, candidate.authors)
        components["author_overlap"] = round(overlap, 4)
    # else: omitted -> weights renormalize below

    components["year_ok"] = _year_ok(query, candidate)
    # Trust the source's body-fulltext index: if a candidate came back from an
    # OpenAlex `filter=fulltext.search:<id>` query, the ID is in the body text
    # but won't appear in title/abstract/doi, so haystack checks would miss it.
    if candidate.match_method in MatchMethod.IDENTIFIER_FULLTEXT_METHODS:
        components["identifier_hit"] = 1.0
    else:
        components["identifier_hit"] = _identifier_hit(query, candidate)

    if candidate.match_method in MatchMethod.IDENTIFIER_FULLTEXT_METHODS:
        weights = {"identifier_hit": 0.95, "title_sim": 0.05}
    elif candidate.match_method in MatchMethod.IDENTIFIER_METHODS:
        weights = {"identifier_hit": 0.9, "title_sim": 0.1}
    elif "author_overlap" in components:
        weights = {"title_sim": 0.5, "author_overlap": 0.3, "year_ok": 0.2}
    else:
        weights = {"title_sim": 0.7, "year_ok": 0.3}

    total_w = sum(weights.values()) or 1.0
    final = sum(components[k] * w for k, w in weights.items()) / total_w
    candidate.match_score = round(final, 4)
    candidate.score_components = components


def score_all(query: MatchQuery, candidates: Iterable[PaperCandidate]) -> list[PaperCandidate]:
    out = list(candidates)
    for c in out:
        score(query, c)
    return out


def drop_below(candidates: Iterable[PaperCandidate], min_score: float) -> list[PaperCandidate]:
    return [c for c in candidates if c.match_score >= min_score]


def within_source_collapse(candidates: Iterable[PaperCandidate]) -> list[PaperCandidate]:
    """Within each source, keep the highest-scoring row per DOI or normalized title."""
    by_key: dict[tuple[str, str], PaperCandidate] = {}
    leftovers: list[PaperCandidate] = []
    for c in candidates:
        key_part = normalize_doi(c.doi) or normalize_title(c.title)
        if not key_part:
            leftovers.append(c)
            continue
        key = (c.source, key_part)
        existing = by_key.get(key)
        if existing is None or c.match_score > existing.match_score:
            by_key[key] = c
    return list(by_key.values()) + leftovers


def cluster(candidates: list[PaperCandidate]) -> list[PaperCandidate]:
    """Attach `cluster_key` to each candidate. Does not collapse rows.

    DOI first; then title-sim + author overlap; else singleton.
    """
    ordered = sorted(candidates, key=lambda c: c.match_score, reverse=True)
    by_doi: dict[str, str] = {}
    title_clusters: list[tuple[str, str, set[str]]] = []  # (cluster_key, normalized_title, surnames)
    for c in ordered:
        doi = normalize_doi(c.doi)
        if doi:
            key = by_doi.get(doi)
            if key is None:
                key = f"doi:{doi}"
                by_doi[doi] = key
            c.cluster_key = key
            continue

        ctitle = normalize_title(c.title)
        c_surnames = set(surnames_of_many(c.authors))
        assigned: Optional[str] = None
        if ctitle:
            for key, ttitle, surnames in title_clusters:
                sim = fuzz.token_set_ratio(ctitle, ttitle)
                if sim >= CLUSTER_TITLE_THRESHOLD and (c_surnames & surnames):
                    assigned = key
                    break
        if assigned is None:
            if ctitle:
                key = f"title:{hashlib.sha1(ctitle.encode('utf-8')).hexdigest()[:16]}"
                title_clusters.append((key, ctitle, c_surnames))
            else:
                key = f"src:{c.source}:{c.source_paper_id}"
            assigned = key
        c.cluster_key = assigned
    return ordered


# --- Component helpers --------------------------------------------------------


def _identifier_hit(query: MatchQuery, candidate: PaperCandidate) -> float:
    if not query.identifiers:
        return 0.0
    haystacks: list[str] = []
    if candidate.doi:
        haystacks.append(candidate.doi.lower())
    if candidate.title:
        haystacks.append(candidate.title.lower())
    raw = candidate.raw or {}
    abstract = _extract_abstract(raw)
    if abstract:
        haystacks.append(abstract.lower())
    if not haystacks:
        return 0.0
    for value in query.identifiers.values():
        v = value.lower()
        if not v:
            continue
        for h in haystacks:
            if v in h:
                return 1.0
    return 0.0


def _extract_abstract(raw: dict) -> Optional[str]:
    if not isinstance(raw, dict):
        return None
    # OpenAlex returns abstract_inverted_index; reconstruct.
    inv = raw.get("abstract_inverted_index")
    if isinstance(inv, dict) and inv:
        positions: dict[int, str] = {}
        for word, idxs in inv.items():
            for i in idxs:
                positions[i] = word
        if positions:
            return " ".join(positions[i] for i in sorted(positions))
    for key in ("abstract", "description", "snippet", "summary"):
        v = raw.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return None


def _year_ok(query: MatchQuery, candidate: PaperCandidate) -> float:
    if candidate.publication_year is None:
        return 0.5
    if query.from_year is None:
        return 0.5
    if candidate.publication_year >= query.from_year:
        return 1.0
    if candidate.publication_year >= query.from_year - 1:
        return 0.5
    return 0.0


