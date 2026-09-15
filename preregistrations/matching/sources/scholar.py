"""Google Scholar adapter.

Two backends, selected by env `SCHOLAR_BACKEND`:
- `scholarly` (default, free): uses the `scholarly` package; sync calls run
  via `asyncio.to_thread`. On CAPTCHA, an in-process flag turns subsequent
  calls into no-ops so the rest of the run keeps moving.
- `serpapi` (paid): uses SerpAPI's google_scholar engine via aiohttp.
"""

from __future__ import annotations

import asyncio
import hashlib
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


NAME = "scholar"
SUPPORTS_FULLTEXT_ID_SEARCH = True
DEFAULT_RATE = 0.2

SERPAPI_URL = "https://serpapi.com/search"

logger = logging.getLogger(__name__)
_cooldown = False


def _backend() -> str:
    return (os.getenv("SCHOLAR_BACKEND") or "scholarly").lower().strip()


def reset_cooldown() -> None:
    """Test hook: clear the in-process cool-down flag."""
    global _cooldown
    _cooldown = False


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
    return await _query(
        session,
        query=f'"{value}"',
        prereg_platform=prereg_platform,
        prereg_id=prereg_id,
        method=method,
        rate_limiter=rate_limiter,
        retry_budget=retry_budget,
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
    q = f'"{title}"'
    if authors:
        q = f"{q} {authors[0]}"
    return await _query(
        session,
        query=q,
        prereg_platform=prereg_platform,
        prereg_id=prereg_id,
        method=method,
        rate_limiter=rate_limiter,
        retry_budget=retry_budget,
        from_year=from_year,
    )


async def _query(
    session: aiohttp.ClientSession,
    *,
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
    from_year: Optional[int] = None,
) -> list[PaperCandidate]:
    global _cooldown
    if _cooldown:
        return []
    backend = _backend()
    if backend == "serpapi":
        return await _query_serpapi(
            session, query, prereg_platform, prereg_id, method,
            rate_limiter=rate_limiter, retry_budget=retry_budget, from_year=from_year,
        )
    try:
        return await _query_scholarly(
            query, prereg_platform, prereg_id, method, rate_limiter=rate_limiter,
        )
    except _ScholarlyBlocked:
        _cooldown = True
        logger.warning(
            "Google Scholar blocked us; cool-down for the rest of the run."
        )
        return []


# --- scholarly backend --------------------------------------------------------


class _ScholarlyBlocked(Exception):
    pass


async def _query_scholarly(
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    *,
    rate_limiter: AsyncLimiter,
) -> list[PaperCandidate]:
    async with rate_limiter:
        return await asyncio.to_thread(
            _scholarly_search_sync, query, prereg_platform, prereg_id, method
        )


def _scholarly_search_sync(
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
) -> list[PaperCandidate]:
    try:
        from scholarly import scholarly  # type: ignore
        from scholarly._navigator import MaxTriesExceededException  # type: ignore
    except ImportError as e:
        logger.error("scholarly not installed: %s", e)
        return []
    try:
        results_iter = scholarly.search_pubs(query)
    except MaxTriesExceededException as e:
        raise _ScholarlyBlocked(str(e))
    out: list[PaperCandidate] = []
    try:
        for _ in range(10):
            try:
                hit = next(results_iter)
            except StopIteration:
                break
            cand = _scholarly_hit_to_candidate(
                hit, prereg_platform, prereg_id, method, query
            )
            if cand:
                out.append(cand)
    except MaxTriesExceededException as e:
        raise _ScholarlyBlocked(str(e))
    return out


def _scholarly_hit_to_candidate(
    hit: dict,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    query: str,
) -> Optional[PaperCandidate]:
    bib = hit.get("bib") or {}
    title = bib.get("title")
    url = hit.get("pub_url") or hit.get("eprint_url")
    cluster_id = hit.get("cluster_id") or hit.get("citedby_url")
    source_paper_id = (
        str(cluster_id)
        if cluster_id
        else hashlib.sha1((url or title or query).encode("utf-8")).hexdigest()[:16]
    )
    authors_raw = bib.get("author") or []
    if isinstance(authors_raw, str):
        authors = [a.strip() for a in authors_raw.split(" and ") if a.strip()]
    else:
        authors = [str(a) for a in authors_raw if a]
    year_raw = bib.get("pub_year")
    try:
        year = int(year_raw) if year_raw else None
    except (TypeError, ValueError):
        year = None
    return PaperCandidate(
        prereg_platform=prereg_platform,
        prereg_id=prereg_id,
        source=NAME,
        source_paper_id=source_paper_id,
        doi=None,
        title=title,
        authors=authors,
        publication_year=year,
        venue=bib.get("venue"),
        paper_url=url,
        pdf_url=hit.get("eprint_url"),
        match_method=method,
        query_string=query,
        raw=hit,
    )


# --- SerpAPI backend ----------------------------------------------------------


async def _query_serpapi(
    session: aiohttp.ClientSession,
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    *,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
    from_year: Optional[int],
) -> list[PaperCandidate]:
    api_key = os.getenv("SERPAPI_KEY")
    if not api_key:
        logger.error("SCHOLAR_BACKEND=serpapi but SERPAPI_KEY is not set.")
        return []
    params = {
        "engine": "google_scholar",
        "q": query,
        "api_key": api_key,
        "num": 10,
    }
    if from_year:
        params["as_ylo"] = str(from_year)
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retry_budget),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((aiohttp.ClientError, TimeoutError)),
        reraise=True,
    ):
        with attempt:
            async with rate_limiter:
                async with session.get(SERPAPI_URL, params=params) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise aiohttp.ClientError(
                            f"GET {SERPAPI_URL} returned {resp.status}: {body[:200]}"
                        )
                    data = await resp.json()
    return _serpapi_results_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=query
    )


def _serpapi_results_to_candidates(
    data: dict,
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> list[PaperCandidate]:
    results = data.get("organic_results") or []
    out: list[PaperCandidate] = []
    for r in results:
        title = r.get("title")
        link = r.get("link")
        info = r.get("publication_info") or {}
        authors_raw = info.get("authors") or []
        if isinstance(authors_raw, list):
            authors = [a.get("name") for a in authors_raw if isinstance(a, dict) and a.get("name")]
        else:
            authors = []
        summary = info.get("summary") or ""
        year = _year_from_summary(summary)
        cluster_id = r.get("result_id") or (r.get("inline_links") or {}).get("cited_by", {}).get("cluster_id")
        source_paper_id = (
            str(cluster_id)
            if cluster_id
            else hashlib.sha1((link or title or query_string).encode("utf-8")).hexdigest()[:16]
        )
        out.append(PaperCandidate(
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            source=NAME,
            source_paper_id=source_paper_id,
            doi=None,
            title=title,
            authors=authors,
            publication_year=year,
            venue=info.get("summary"),
            paper_url=link,
            pdf_url=(r.get("resources") or [{}])[0].get("link") if r.get("resources") else None,
            match_method=method,
            query_string=query_string,
            raw=r,
        ))
    return out


def _year_from_summary(summary: str) -> Optional[int]:
    import re
    m = re.search(r"\b(19|20)\d{2}\b", summary or "")
    return int(m.group(0)) if m else None
