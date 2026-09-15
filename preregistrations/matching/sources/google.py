"""Google Web Search adapter.

Two backends, selected by env `GOOGLE_BACKEND`:

- `cse` (default): Google Custom Search JSON API. Requires `GOOGLE_CSE_API_KEY`
  and `GOOGLE_CSE_ID`. Free for the first 100 queries/day, $5/1000 after.
  Configure a Custom Search Engine at https://programmablesearchengine.google.com/
  set to "Search the entire web".
- `serpapi`: SerpAPI's google engine. Requires `SERPAPI_KEY`.

This adapter's sweet spot is finding papers/dissertations/preprints that
cite a pre-reg URL (e.g. "aspredicted.org/22dq47") in their text.
Identifier-only searches make sense for `aspredicted_url` and `osf_guid`;
DOI lookups fall back to the bibliographic sources.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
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


NAME = "google"
SUPPORTS_FULLTEXT_ID_SEARCH = True
DEFAULT_RATE = 1.0

CSE_URL = "https://www.googleapis.com/customsearch/v1"
SERPAPI_URL = "https://serpapi.com/search"

logger = logging.getLogger(__name__)
_NO_CREDS_WARNED = False


def _backend() -> str:
    return (os.getenv("GOOGLE_BACKEND") or "cse").lower().strip()


def _have_creds() -> bool:
    if _backend() == "serpapi":
        return bool(os.getenv("SERPAPI_KEY"))
    return bool(os.getenv("GOOGLE_CSE_API_KEY") and os.getenv("GOOGLE_CSE_ID"))


def _warn_once_if_no_creds() -> None:
    global _NO_CREDS_WARNED
    if _NO_CREDS_WARNED or _have_creds():
        return
    if _backend() == "serpapi":
        logger.warning("Google adapter: SERPAPI_KEY not set; returning no results.")
    else:
        logger.warning(
            "Google adapter: GOOGLE_CSE_API_KEY and/or GOOGLE_CSE_ID not set; "
            "returning no results. Create a CSE at "
            "https://programmablesearchengine.google.com/ and get an API key at "
            "https://console.cloud.google.com/apis/credentials"
        )
    _NO_CREDS_WARNED = True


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
    # Quoted phrase search -- the URL form is highly distinctive
    query = f'"{value}"'
    return await _search(
        session, query, prereg_platform, prereg_id, method,
        rate_limiter=rate_limiter, retry_budget=retry_budget,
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
    # Opt-in via GOOGLE_TITLE_SEARCH=true. Off by default because Google
    # is paid and the URL identifier path is the high-value signal; title
    # is mostly noise compared to what OpenAlex/CORE already cover.
    if (os.getenv("GOOGLE_TITLE_SEARCH") or "false").lower() != "true":
        return []
    if not authors:
        return []
    method = MatchMethod.TITLE_AUTHOR
    query = f'"{title}" {authors[0]} filetype:pdf'
    return await _search(
        session, query, prereg_platform, prereg_id, method,
        rate_limiter=rate_limiter, retry_budget=retry_budget,
    )


async def _search(
    session: aiohttp.ClientSession,
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    *,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
) -> list[PaperCandidate]:
    _warn_once_if_no_creds()
    if not _have_creds():
        return []
    if _backend() == "serpapi":
        return await _serpapi(
            session, query, prereg_platform, prereg_id, method,
            rate_limiter=rate_limiter, retry_budget=retry_budget,
        )
    return await _cse(
        session, query, prereg_platform, prereg_id, method,
        rate_limiter=rate_limiter, retry_budget=retry_budget,
    )


async def _cse(
    session: aiohttp.ClientSession,
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    *,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
) -> list[PaperCandidate]:
    params = {
        "key": os.getenv("GOOGLE_CSE_API_KEY"),
        "cx": os.getenv("GOOGLE_CSE_ID"),
        "q": query,
        "num": 10,
    }
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retry_budget),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((aiohttp.ClientError, TimeoutError)),
        reraise=True,
    ):
        with attempt:
            async with rate_limiter:
                async with session.get(CSE_URL, params=params) as resp:
                    if resp.status == 429:
                        body = await resp.text()
                        logger.warning("CSE rate limited: %s", body[:200])
                        return []
                    if resp.status != 200:
                        body = await resp.text()
                        raise aiohttp.ClientError(
                            f"GET {CSE_URL} returned {resp.status}: {body[:200]}"
                        )
                    data = await resp.json()
    return cse_items_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=query
    )


async def _serpapi(
    session: aiohttp.ClientSession,
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    *,
    rate_limiter: AsyncLimiter,
    retry_budget: int,
) -> list[PaperCandidate]:
    params = {
        "engine": "google",
        "q": query,
        "api_key": os.getenv("SERPAPI_KEY"),
        "num": 10,
    }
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
    return serpapi_results_to_candidates(
        data, prereg_platform, prereg_id, method=method, query_string=query
    )


# --- Parsers (pure, tested offline) ------------------------------------------


_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def cse_items_to_candidates(
    data: dict,
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> list[PaperCandidate]:
    items = data.get("items") or []
    out: list[PaperCandidate] = []
    for it in items:
        link = it.get("link") or ""
        title = it.get("title") or it.get("htmlTitle")
        snippet = it.get("snippet") or it.get("htmlSnippet") or ""
        sid = hashlib.sha1(link.encode("utf-8")).hexdigest()[:16] if link else None
        if sid is None:
            continue
        m = _YEAR_RE.search(snippet)
        year = int(m.group(0)) if m else None
        doi = _extract_doi(link) or _extract_doi(snippet)
        out.append(PaperCandidate(
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            source=NAME,
            source_paper_id=sid,
            doi=doi,
            title=title,
            authors=[],
            publication_year=year,
            venue=it.get("displayLink"),
            paper_url=link,
            pdf_url=link if link.lower().endswith(".pdf") else None,
            match_method=method,
            query_string=query_string,
            raw={"link": link, "snippet": snippet, "title": title},
        ))
    return out


def serpapi_results_to_candidates(
    data: dict,
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> list[PaperCandidate]:
    items = data.get("organic_results") or []
    out: list[PaperCandidate] = []
    for it in items:
        link = it.get("link") or ""
        title = it.get("title")
        snippet = it.get("snippet") or ""
        sid = hashlib.sha1(link.encode("utf-8")).hexdigest()[:16] if link else None
        if sid is None:
            continue
        m = _YEAR_RE.search(snippet)
        year = int(m.group(0)) if m else None
        doi = _extract_doi(link) or _extract_doi(snippet)
        out.append(PaperCandidate(
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            source=NAME,
            source_paper_id=sid,
            doi=doi,
            title=title,
            authors=[],
            publication_year=year,
            venue=it.get("displayed_link") or it.get("source"),
            paper_url=link,
            pdf_url=link if link.lower().endswith(".pdf") else None,
            match_method=method,
            query_string=query_string,
            raw={"link": link, "snippet": snippet, "title": title},
        ))
    return out


_DOI_IN_TEXT = re.compile(
    r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.IGNORECASE
)


def _extract_doi(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    m = _DOI_IN_TEXT.search(text)
    return m.group(0).lower() if m else None
