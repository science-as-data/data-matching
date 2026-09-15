"""OpenAlex adapter -- free REST API, polite pool via email."""

from __future__ import annotations

import logging
import os
from typing import Optional

import aiohttp
from aiolimiter import AsyncLimiter
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from models import (
    MatchMethod,
    PaperCandidate,
    method_for_identifier_scheme,
    method_for_identifier_scheme_fulltext,
)


NAME = "openalex"
SUPPORTS_FULLTEXT_ID_SEARCH = True
# OpenAlex `filter=fulltext.search:<id>` hits the parsed body text of works
# where OpenAlex has fulltext (PMC + some OA sources). Higher precision than
# the broad `?search=` parameter, narrower coverage.
SUPPORTS_BODY_FULLTEXT_ID_SEARCH = True
DEFAULT_RATE = 8.0

API_BASE = "https://api.openalex.org/works"
USER_AGENT = "study-preregistrations-matcher/0.1"

logger = logging.getLogger(__name__)


def _mailto() -> Optional[str]:
    email = os.getenv("OPENALEX_EMAIL")
    return email or None


def _api_key() -> Optional[str]:
    key = os.getenv("OPENALEX_API_KEY")
    return key or None


def _headers() -> dict:
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    key = _api_key()
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


async def _get_json(
    session: aiohttp.ClientSession,
    url: str,
    params: dict,
    *,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
) -> dict:
    mailto = _mailto()
    if mailto:
        params = {**params, "mailto": mailto}
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retry_budget),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((aiohttp.ClientError, TimeoutError)),
        reraise=True,
    ):
        with attempt:
            async with rate_limiter:
                async with session.get(url, params=params, headers=_headers()) as resp:
                    if resp.status == 404:
                        return {}
                    if resp.status != 200:
                        body = await resp.text()
                        raise aiohttp.ClientError(
                            f"GET {url} returned {resp.status}: {body[:200]}"
                        )
                    return await resp.json()
    return {}


async def search_by_identifier(
    session: aiohttp.ClientSession,
    scheme: str,
    value: str,
    *,
    prereg_platform: str,
    prereg_id: str,
    from_date: Optional[str] = None,
    rate_limiter: AsyncLimiter,
    retry_budget: int = 3,
) -> list[PaperCandidate]:
    method = method_for_identifier_scheme(scheme)
    if scheme == "doi":
        url = f"{API_BASE}/https://doi.org/{value}"
        data = await _get_json(session, url, {}, rate_limiter=rate_limiter, retry_budget=retry_budget)
        if not data:
            return []
        cand = _work_to_candidate(
            data, prereg_platform, prereg_id, method=method, query_string=f"doi:{value}"
        )
        return [cand] if cand else []

    # Identifier full-text via /works?search=...
    params: dict = {"search": value, "per-page": 25}
    if from_date:
        params["filter"] = f"from_publication_date:{from_date}"
    data = await _get_json(
        session, API_BASE, params, rate_limiter=rate_limiter, retry_budget=retry_budget
    )
    return _results_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=f"search:{value}"
    )


async def search_by_identifier_fulltext(
    session: aiohttp.ClientSession,
    scheme: str,
    value: str,
    *,
    prereg_platform: str,
    prereg_id: str,
    from_date: Optional[str] = None,
    rate_limiter: AsyncLimiter,
    retry_budget: int = 3,
) -> list[PaperCandidate]:
    """Find works whose indexed body text contains `value`.

    Uses OpenAlex's `filter=fulltext.search:<value>`, which targets the
    parsed full text (PMC + some OA sources) rather than title/abstract.
    DOIs are skipped: the canonical /works/doi:... lookup is already exact.

    For `prereg_url` (AsPredicted, OSF when present), the URL form is
    useless: OpenAlex's index tokenizes dots/slashes as separators and the
    bare slug alone is too unspecific (it's 5-6 char alphanumeric and
    collides with protein mutations, specimen IDs, etc.). The empirical
    fix is to AND the slug with the word "preregistered" (the past-
    participle form is the dominant citation style in methods sections).
    """
    if scheme == "doi":
        return []
    method = method_for_identifier_scheme_fulltext(scheme)
    query_value = _fulltext_query_for_scheme(scheme, value)
    filters = [f"fulltext.search:{query_value}"]
    if from_date:
        filters.append(f"from_publication_date:{from_date}")
    params: dict = {"filter": ",".join(filters), "per-page": 25}
    data = await _get_json(
        session, API_BASE, params, rate_limiter=rate_limiter, retry_budget=retry_budget
    )
    return _results_to_candidates(
        data, prereg_platform, prereg_id,
        method=method, query_string=f"fulltext.search:{query_value}",
    )


def _fulltext_query_for_scheme(scheme: str, value: str) -> str:
    """Build the AND-joined token sequence to send to fulltext.search.

    For prereg_url, strip down to the slug and add the disambiguation
    token "preregistered". For everything else, the raw value is
    sufficiently unique (AEARCTR-, NCT, OSF GUID).
    """
    if scheme == "prereg_url":
        slug = value.rstrip("/").rsplit("/", 1)[-1]
        return f"{slug} preregistered" if slug else value
    return value


async def search_by_title_author(
    session: aiohttp.ClientSession,
    title: str,
    authors: list[str],
    from_year: Optional[int],
    *,
    prereg_platform: str,
    prereg_id: str,
    rate_limiter: AsyncLimiter,
    retry_budget: int = 3,
) -> list[PaperCandidate]:
    method = MatchMethod.TITLE_AUTHOR if authors else MatchMethod.TITLE_YEAR
    params: dict = {"search": title, "per-page": 25}
    if from_year:
        params["filter"] = f"from_publication_date:{from_year}-01-01"
    data = await _get_json(
        session, API_BASE, params, rate_limiter=rate_limiter, retry_budget=retry_budget
    )
    return _results_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=f"search:{title[:200]}"
    )


# --- Parsing ------------------------------------------------------------------


def _results_to_candidates(
    data: dict,
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> list[PaperCandidate]:
    results = data.get("results") or []
    out: list[PaperCandidate] = []
    for work in results[:25]:
        cand = _work_to_candidate(
            work, prereg_platform, prereg_id, method=method, query_string=query_string
        )
        if cand is not None:
            out.append(cand)
    return out


def _work_to_candidate(
    work: dict,
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> Optional[PaperCandidate]:
    wid = work.get("id")
    if not wid:
        return None
    source_paper_id = wid.rsplit("/", 1)[-1]
    doi = work.get("doi")
    if isinstance(doi, str):
        # OpenAlex returns DOIs as "https://doi.org/10.x/y"
        doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "").lower() or None
    authorships = work.get("authorships") or []
    authors = [
        a.get("author", {}).get("display_name")
        for a in authorships
        if isinstance(a, dict) and a.get("author")
    ]
    authors = [a for a in authors if a]
    venue = None
    primary_loc = work.get("primary_location") or {}
    if isinstance(primary_loc, dict):
        source_obj = primary_loc.get("source") or {}
        if isinstance(source_obj, dict):
            venue = source_obj.get("display_name")
    oa = work.get("open_access") or {}
    pdf_url = oa.get("oa_url") if isinstance(oa, dict) else None
    return PaperCandidate(
        prereg_platform=prereg_platform,
        prereg_id=prereg_id,
        source=NAME,
        source_paper_id=source_paper_id,
        doi=doi,
        title=work.get("display_name") or work.get("title"),
        authors=authors,
        publication_year=work.get("publication_year"),
        venue=venue,
        paper_url=work.get("id"),
        pdf_url=pdf_url,
        match_method=method,
        query_string=query_string,
        raw=work,
    )
