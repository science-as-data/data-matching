"""Data models for the matching subproject.

`MatchQuery` is the platform-neutral view of a pre-registration handed to
source adapters. `PaperCandidate` is one row of output per (prereg, source,
source_paper_id). `MatchRun` summarizes one CLI invocation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional


class MatchMethod:
    IDENTIFIER_DOI = "identifier_doi"
    IDENTIFIER_NCT = "identifier_nct"
    IDENTIFIER_AEA_RCT = "identifier_aea_rct"
    IDENTIFIER_OSF_GUID = "identifier_osf_guid"
    IDENTIFIER_PREREG_URL = "identifier_prereg_url"
    # Fulltext-indexed identifier hits (e.g. OpenAlex `filter=fulltext.search`):
    # the ID appears in the body of an indexed work, not just title/abstract.
    IDENTIFIER_FULLTEXT_NCT = "identifier_fulltext_nct"
    IDENTIFIER_FULLTEXT_AEA_RCT = "identifier_fulltext_aea_rct"
    IDENTIFIER_FULLTEXT_OSF_GUID = "identifier_fulltext_osf_guid"
    IDENTIFIER_FULLTEXT_PREREG_URL = "identifier_fulltext_prereg_url"
    TITLE_YEAR = "title_year"
    TITLE_AUTHOR = "title_author"
    TITLE_ONLY = "title_only"

    IDENTIFIER_FULLTEXT_METHODS = frozenset({
        IDENTIFIER_FULLTEXT_NCT,
        IDENTIFIER_FULLTEXT_AEA_RCT,
        IDENTIFIER_FULLTEXT_OSF_GUID,
        IDENTIFIER_FULLTEXT_PREREG_URL,
    })

    IDENTIFIER_METHODS = frozenset({
        IDENTIFIER_DOI,
        IDENTIFIER_NCT,
        IDENTIFIER_AEA_RCT,
        IDENTIFIER_OSF_GUID,
        IDENTIFIER_PREREG_URL,
    }) | IDENTIFIER_FULLTEXT_METHODS


_IDENTIFIER_METHOD_BY_SCHEME = {
    "doi": MatchMethod.IDENTIFIER_DOI,
    "nct": MatchMethod.IDENTIFIER_NCT,
    "aea_rct": MatchMethod.IDENTIFIER_AEA_RCT,
    "osf_guid": MatchMethod.IDENTIFIER_OSF_GUID,
    "prereg_url": MatchMethod.IDENTIFIER_PREREG_URL,
}

_IDENTIFIER_FULLTEXT_METHOD_BY_SCHEME = {
    "nct": MatchMethod.IDENTIFIER_FULLTEXT_NCT,
    "aea_rct": MatchMethod.IDENTIFIER_FULLTEXT_AEA_RCT,
    "osf_guid": MatchMethod.IDENTIFIER_FULLTEXT_OSF_GUID,
    "prereg_url": MatchMethod.IDENTIFIER_FULLTEXT_PREREG_URL,
}


def method_for_identifier_scheme(scheme: str) -> str:
    return _IDENTIFIER_METHOD_BY_SCHEME[scheme]


def method_for_identifier_scheme_fulltext(scheme: str) -> str:
    return _IDENTIFIER_FULLTEXT_METHOD_BY_SCHEME[scheme]


@dataclass
class MatchQuery:
    prereg_platform: str
    prereg_id: str
    prereg_url: Optional[str] = None
    title: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    registration_date: Optional[date] = None
    identifiers: dict[str, str] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def from_year(self) -> Optional[int]:
        return self.registration_date.year if self.registration_date else None

    def to_dict(self) -> dict:
        return {
            "prereg_platform": self.prereg_platform,
            "prereg_id": self.prereg_id,
            "prereg_url": self.prereg_url,
            "title": self.title,
            "authors": list(self.authors),
            "registration_date": (
                self.registration_date.isoformat() if self.registration_date else None
            ),
            "identifiers": dict(self.identifiers),
            "keywords": list(self.keywords),
        }


@dataclass
class PaperCandidate:
    prereg_platform: str
    prereg_id: str
    source: str
    source_paper_id: str
    doi: Optional[str] = None
    title: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    publication_year: Optional[int] = None
    venue: Optional[str] = None
    paper_url: Optional[str] = None
    pdf_url: Optional[str] = None
    match_method: str = ""
    match_score: float = 0.0
    score_components: dict[str, float] = field(default_factory=dict)
    cluster_key: Optional[str] = None
    query_string: Optional[str] = None
    raw: Optional[dict] = None
    fetched_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self, include_raw: bool = False) -> dict:
        data = {
            "prereg_platform": self.prereg_platform,
            "prereg_id": self.prereg_id,
            "source": self.source,
            "source_paper_id": self.source_paper_id,
            "doi": self.doi,
            "title": self.title,
            "authors": list(self.authors),
            "publication_year": self.publication_year,
            "venue": self.venue,
            "paper_url": self.paper_url,
            "pdf_url": self.pdf_url,
            "match_method": self.match_method,
            "match_score": self.match_score,
            "score_components": dict(self.score_components),
            "cluster_key": self.cluster_key,
            "query_string": self.query_string,
            "fetched_at": self.fetched_at.isoformat(),
        }
        if include_raw:
            data["raw"] = self.raw
        return data


@dataclass
class MatchRun:
    run_id: str
    prereg_platform: str
    sources: list[str]
    prereg_count: int = 0
    candidate_count: int = 0
    started_at: datetime = field(default_factory=datetime.utcnow)
    finished_at: Optional[datetime] = None
    cli_args: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "prereg_platform": self.prereg_platform,
            "sources": list(self.sources),
            "prereg_count": self.prereg_count,
            "candidate_count": self.candidate_count,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "cli_args": dict(self.cli_args),
        }
