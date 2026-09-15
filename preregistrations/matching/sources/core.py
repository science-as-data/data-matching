"""CORE.ac.uk adapter -- free REST v3, requires Bearer API key."""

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

from models import MatchMethod, PaperCandidate, method_for_identifier_scheme


NAME = "core"
SUPPORTS_FULLTEXT_ID_SEARCH = True
DEFAULT_RATE = 1.0

API_URL = "https://api.core.ac.uk/v3/search/works"
USER_AGENT = "study-preregistrations-matcher/0.1"

logger = logging.getLogger(__name__)
_NO_KEY_WARNED = False


def _api_key() -> Optional[str]:
    global _NO_KEY_WARNED
    key = os.getenv("CORE_API_KEY")
    if not key and not _NO_KEY_WARNED:
        logger.warning("CORE_API_KEY not set; CORE adapter will return no results.")
        _NO_KEY_WARNED = True
    return key or None


def _headers(key: str) -> dict:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }


async def _post_search(
    session: aiohttp.ClientSession,
    q: str,
    limit: int,
    *,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
) -> dict:
    key = _api_key()
    if not key:
        return {}
    payload = {"q": q, "limit": limit}
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retry_budget),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((aiohttp.ClientError, TimeoutError)),
        reraise=True,
    ):
        with attempt:
            async with rate_limiter:
                async with session.post(API_URL, json=payload, headers=_headers(key)) as resp:
                    if resp.status in (401, 403):
                        body = await resp.text()
                        logger.error("CORE auth failed (%s): %s", resp.status, body[:200])
                        return {}
                    if resp.status != 200:
                        body = await resp.text()
                        raise aiohttp.ClientError(
                            f"POST {API_URL} returned {resp.status}: {body[:200]}"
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
    quoted = value.replace('"', '\\"')
    if scheme == "doi":
        q = f'doi:"{quoted}"'
        limit = 5
    else:
        q = f'fullText:"{quoted}"'
        limit = 10
    data = await _post_search(
        session, q, limit, rate_limiter=rate_limiter, retry_budget=retry_budget
    )
    return _results_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=q
    )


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
    t = title.replace('"', '\\"')
    parts = [f'title:"{t}"']
    if authors:
        first = authors[0].replace('"', '\\"')
        parts.append(f'authors:"{first}"')
    if from_year:
        parts.append(f"yearPublished>={from_year}")
    q = " AND ".join(parts)
    data = await _post_search(
        session, q, 10, rate_limiter=rate_limiter, retry_budget=retry_budget
    )
    return _results_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=q
    )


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
    for work in results:
        wid = work.get("id")
        if wid is None:
            continue
        authors_raw = work.get("authors") or []
        authors = [
            a.get("name") if isinstance(a, dict) else str(a)
            for a in authors_raw
            if (isinstance(a, dict) and a.get("name")) or (isinstance(a, str) and a)
        ]
        doi = work.get("doi")
        if isinstance(doi, str):
            doi = doi.replace("https://doi.org/", "").lower() or None
        out.append(PaperCandidate(
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            source=NAME,
            source_paper_id=str(wid),
            doi=doi,
            title=work.get("title"),
            authors=authors,
            publication_year=work.get("yearPublished"),
            venue=work.get("publisher"),
            paper_url=work.get("downloadUrl") or work.get("sourceFulltextUrls", [None])[0],
            pdf_url=work.get("downloadUrl"),
            match_method=method,
            query_string=query_string,
            raw=work,
        ))
    return out
