"""DuckDuckGo web search adapter.

Same use case as the `google` adapter -- find papers/preprints that cite a
pre-reg identifier (URL, OSF GUID, NCT id, AEARCTR id, DOI) verbatim in
their text. DuckDuckGo has no official web-search API, so this wraps the
`ddgs` package (formerly `duckduckgo_search`), which scrapes DDG's HTML
endpoint. Sync calls run via `asyncio.to_thread`, mirroring the `scholarly`
backend in `scholar.py`.

DDG rate-limits aggressively from a single IP. The default rate is low
(0.3 rps) and a process-local cool-down flag turns subsequent calls into
no-ops once `RatelimitException` is raised, so the rest of the run keeps
moving with the other sources.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from typing import Optional

import aiohttp
from aiolimiter import AsyncLimiter

from models import MatchMethod, PaperCandidate, method_for_identifier_scheme


NAME = "duckduckgo"
SUPPORTS_FULLTEXT_ID_SEARCH = True
DEFAULT_RATE = 0.3

logger = logging.getLogger(__name__)
_cooldown = False
_NO_LIB_WARNED = False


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
    # DDG's web index does not preserve URL paths (probed 2026-05-16:
    # both quoted and bare `aspredicted.org/<slug>` queries return generic
    # results about AsPredicted-as-a-platform, not pages mentioning the
    # specific slug). The other identifier schemes (DOI, NCT, AEARCTR,
    # OSF GUID) ARE distinctive enough that DDG should match, but the
    # orchestrator already skips `prereg_url` for non-google sources, so
    # only those remaining schemes reach this function.
    if scheme == "prereg_url":
        return []
    method = method_for_identifier_scheme(scheme)
    query = f'"{value}"'
    return await _query(
        query, prereg_platform, prereg_id, method,
        rate_limiter=rate_limiter,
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
    # On by default: DDG's value over the bibliographic sources is that it
    # indexes lab pages, dissertation repos, blog summaries, and PDFs that
    # OpenAlex / CORE / Scholar don't see. Set DUCKDUCKGO_TITLE_SEARCH=false
    # to disable.
    if (os.getenv("DUCKDUCKGO_TITLE_SEARCH") or "true").lower() != "true":
        return []
    if not authors:
        return []
    method = MatchMethod.TITLE_AUTHOR
    query = f'"{title}" {authors[0]} filetype:pdf'
    return await _query(
        query, prereg_platform, prereg_id, method,
        rate_limiter=rate_limiter,
    )


async def _query(
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    *,
    rate_limiter: AsyncLimiter,
) -> list[PaperCandidate]:
    global _cooldown
    if _cooldown:
        return []
    async with rate_limiter:
        try:
            results = await asyncio.to_thread(_ddgs_search_sync, query)
        except _DuckDuckGoBlocked as e:
            _cooldown = True
            logger.warning(
                "DuckDuckGo rate-limited us (%s); cool-down for the rest of the run.",
                e,
            )
            return []
    return ddgs_results_to_candidates(
        results, prereg_platform, prereg_id, method=method, query_string=query
    )


class _DuckDuckGoBlocked(Exception):
    pass


def _warn_once_if_no_lib() -> None:
    global _NO_LIB_WARNED
    if _NO_LIB_WARNED:
        return
    logger.warning(
        "DuckDuckGo adapter: `ddgs` package not installed; returning no results. "
        "Add `ddgs` to requirements and `pip install` it."
    )
    _NO_LIB_WARNED = True


def _ddgs_search_sync(query: str) -> list[dict]:
    try:
        # `ddgs` is the current package name (the older `duckduckgo_search`
        # is a compatibility alias). Prefer the new one, fall back.
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore
    except ImportError:
        _warn_once_if_no_lib()
        return []
    try:
        # RatelimitException / DuckDuckGoSearchException live under different
        # paths across ddgs versions; catch by name rather than import.
        with DDGS() as ddg:
            return list(ddg.text(query, max_results=10))
    except Exception as e:
        name = type(e).__name__
        if "Ratelimit" in name or "DuckDuckGoSearch" in name:
            raise _DuckDuckGoBlocked(f"{name}: {e}")
        # Unknown failure -- log and return empty so the rest of the run
        # keeps moving (matches the _safe_call wrappers in orchestrator.py).
        logger.warning("DuckDuckGo search failed: %s: %s", name, e)
        return []


# --- Parser (pure, tested offline) -------------------------------------------


_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_DOI_IN_TEXT = re.compile(
    r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.IGNORECASE
)


def ddgs_results_to_candidates(
    results: list[dict],
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> list[PaperCandidate]:
    out: list[PaperCandidate] = []
    for it in results or []:
        # `ddgs.text()` returns `{title, href, body}`; older `duckduckgo_search`
        # versions used `{title, href, body}` too but a few forks shipped
        # `{title, link, snippet}`. Accept both.
        link = it.get("href") or it.get("link") or ""
        title = it.get("title")
        snippet = it.get("body") or it.get("snippet") or ""
        if not link:
            continue
        sid = hashlib.sha1(link.encode("utf-8")).hexdigest()[:16]
        m = _YEAR_RE.search(snippet)
        year = int(m.group(0)) if m else None
        doi_m = _DOI_IN_TEXT.search(link) or _DOI_IN_TEXT.search(snippet)
        doi = doi_m.group(0).lower() if doi_m else None
        out.append(PaperCandidate(
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            source=NAME,
            source_paper_id=sid,
            doi=doi,
            title=title,
            authors=[],
            publication_year=year,
            venue=it.get("hostname"),
            paper_url=link,
            pdf_url=link if link.lower().endswith(".pdf") else None,
            match_method=method,
            query_string=query_string,
            raw={"link": link, "snippet": snippet, "title": title},
        ))
    return out
