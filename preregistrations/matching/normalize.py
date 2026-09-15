"""String normalization helpers shared by adapters, scoring, and clustering."""

from __future__ import annotations

import re
from typing import Iterable, Optional

from unidecode import unidecode


_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_LEADING_THE_RE = re.compile(r"^the\s+", re.IGNORECASE)
_DOI_PREFIX_RE = re.compile(r"^\s*(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)


def normalize_title(title: Optional[str]) -> str:
    if not title:
        return ""
    t = unidecode(title).lower()
    t = _LEADING_THE_RE.sub("", t)
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    d = _DOI_PREFIX_RE.sub("", doi.strip()).lower()
    return d or None


_EMAIL_RE = re.compile(r"\S+@\S+")


def parse_authors(raw: Optional[str]) -> list[str]:
    """Best-effort split of a freeform author string into surnames.

    AsPredicted ships `authors` as multi-line "Name (Affiliation) - email"
    per line; AEA RCT ships PIs joined with "; " and sometimes
    annotated with affiliations ("Esther Duflo (MIT)"). Other platforms hand
    us a structured list -- those callers should pre-split before calling.
    """
    if not raw:
        return []
    cleaned = re.sub(r"\([^)]*\)", " ", raw)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = cleaned.replace(" and ", ";").replace(" & ", ";")
    parts = re.split(r"[;,/\n]", cleaned)
    surnames: list[str] = []
    for part in parts:
        # Drop trailing " - <anything>" (the AsPredicted email separator,
        # already empty after _EMAIL_RE, leaves a dangling dash).
        part = re.split(r"\s[-–]\s", part, maxsplit=1)[0]
        s = surname_of(part)
        if s:
            surnames.append(s)
    return _dedup_preserving_order(surnames)


def surname_of(name: Optional[str]) -> Optional[str]:
    """Extract a normalized surname token from a single person name."""
    if not name:
        return None
    n = unidecode(name).strip()
    if not n:
        return None
    if "," in n:
        # "Last, First" form
        last = n.split(",", 1)[0].strip()
    else:
        tokens = [t for t in n.split() if t]
        if not tokens:
            return None
        last = tokens[-1]
    last = _PUNCT_RE.sub("", last).lower()
    return last or None


def surnames_of_many(names: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for name in names:
        s = surname_of(name)
        if s:
            seen.append(s)
    return _dedup_preserving_order(seen)


def author_overlap(query_surnames: list[str], candidate_authors: list[str]) -> float:
    """Fraction of query surnames that appear in the candidate's author list."""
    if not query_surnames:
        return 0.0
    cand = set(surnames_of_many(candidate_authors))
    if not cand:
        return 0.0
    hits = sum(1 for s in query_surnames if s in cand)
    return hits / len(query_surnames)


def _dedup_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
