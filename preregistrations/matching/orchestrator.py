"""Per-prereg fan-out across source adapters, then score + cluster.

`build_rate_limiters` is called once per run by `main.py` and passed to
`match_one` for each pre-reg. Scopus needs an additional `driver_holder`
kwarg (its adapter knows to no-op when the holder is None).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Iterable, Optional

import aiohttp
from aiolimiter import AsyncLimiter

import sources
from dedupe import cluster, drop_below, score_all, within_source_collapse
from models import MatchQuery, PaperCandidate


logger = logging.getLogger(__name__)


def build_rate_limiters(selected: Iterable[str]) -> dict[str, AsyncLimiter]:
    """One AsyncLimiter per source, parameterised so 1 acquire = 1 request.

    `AsyncLimiter(max_rate, time_period)` requires max_rate >= the acquire
    amount (default 1). For sub-1-RPS sources (DDG default 0.3, scholar
    default 0.2, scopus 0.5) we invert the period instead: 1 token per
    `1/rps` seconds.
    """
    import os
    limiters: dict[str, AsyncLimiter] = {}
    for name in selected:
        mod = sources.get(name)
        rps = float(os.getenv(f"{name.upper()}_RPS", str(mod.DEFAULT_RATE)))
        rps = max(rps, 0.01)
        if rps >= 1.0:
            limiters[name] = AsyncLimiter(rps, 1)
        else:
            limiters[name] = AsyncLimiter(1, 1.0 / rps)
    return limiters


async def match_one(
    query: MatchQuery,
    *,
    selected_sources: list[str],
    session: aiohttp.ClientSession,
    rate_limiters: dict[str, AsyncLimiter],
    scopus_driver=None,
    min_score: float,
) -> list[PaperCandidate]:
    tasks: list[asyncio.Task] = []

    for name in selected_sources:
        mod = sources.get(name)
        limiter = rate_limiters[name]
        for scheme, value in query.identifiers.items():
            if not value:
                continue
            if name == "scopus" and scheme != "doi":
                continue
            if name != "scopus" and not (mod.SUPPORTS_FULLTEXT_ID_SEARCH or scheme == "doi"):
                continue
            # prereg_url is a Google-only signal. Probes confirmed:
            # OpenAlex and DuckDuckGo both tokenize URL paths as stopwords
            # and return noise; only Google's full-text index preserves
            # the slug-path string verbatim.
            if scheme == "prereg_url" and name != "google":
                continue
            tasks.append(asyncio.create_task(_safe_call_identifier(
                mod, session, scheme, value,
                prereg_platform=query.prereg_platform,
                prereg_id=query.prereg_id,
                from_date=(
                    query.registration_date.isoformat() if query.registration_date else None
                ),
                rate_limiter=limiter,
                scopus_driver=scopus_driver,
            )))

            # Body-fulltext identifier search (OpenAlex `filter=fulltext.search`).
            # Skips DOI (the canonical lookup is already exact) and only fires
            # for sources that opt in via SUPPORTS_BODY_FULLTEXT_ID_SEARCH.
            if (
                scheme != "doi"
                and getattr(mod, "SUPPORTS_BODY_FULLTEXT_ID_SEARCH", False)
                and hasattr(mod, "search_by_identifier_fulltext")
            ):
                tasks.append(asyncio.create_task(_safe_call_identifier_fulltext(
                    mod, session, scheme, value,
                    prereg_platform=query.prereg_platform,
                    prereg_id=query.prereg_id,
                    from_date=(
                        query.registration_date.isoformat() if query.registration_date else None
                    ),
                    rate_limiter=limiter,
                )))

        if query.title:
            tasks.append(asyncio.create_task(_safe_call_title(
                mod, session,
                title=query.title,
                authors=query.authors,
                from_year=query.from_year,
                prereg_platform=query.prereg_platform,
                prereg_id=query.prereg_id,
                rate_limiter=limiter,
                scopus_driver=scopus_driver,
            )))

    if not tasks:
        return []

    chunks = await asyncio.gather(*tasks, return_exceptions=False)
    candidates: list[PaperCandidate] = []
    for chunk in chunks:
        candidates.extend(chunk)

    candidates = score_all(query, candidates)
    candidates = within_source_collapse(candidates)
    candidates = drop_below(candidates, min_score)
    candidates = cluster(candidates)
    return candidates


async def _safe_call_identifier(
    mod,
    session: aiohttp.ClientSession,
    scheme: str,
    value: str,
    *,
    prereg_platform: str,
    prereg_id: str,
    from_date: Optional[str],
    rate_limiter: AsyncLimiter,
    scopus_driver,
) -> list[PaperCandidate]:
    kwargs = dict(
        prereg_platform=prereg_platform,
        prereg_id=prereg_id,
        from_date=from_date,
        rate_limiter=rate_limiter,
    )
    if mod.NAME == "scopus":
        kwargs["driver_holder"] = scopus_driver
    try:
        return await mod.search_by_identifier(session, scheme, value, **kwargs)
    except Exception as e:
        logger.warning("%s identifier search failed for %s=%s: %s", mod.NAME, scheme, value, e)
        return []


async def _safe_call_identifier_fulltext(
    mod,
    session: aiohttp.ClientSession,
    scheme: str,
    value: str,
    *,
    prereg_platform: str,
    prereg_id: str,
    from_date: Optional[str],
    rate_limiter: AsyncLimiter,
) -> list[PaperCandidate]:
    try:
        return await mod.search_by_identifier_fulltext(
            session, scheme, value,
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            from_date=from_date,
            rate_limiter=rate_limiter,
        )
    except Exception as e:
        logger.warning(
            "%s fulltext identifier search failed for %s=%s: %s",
            mod.NAME, scheme, value, e,
        )
        return []


async def _safe_call_title(
    mod,
    session: aiohttp.ClientSession,
    *,
    title: str,
    authors: list[str],
    from_year: Optional[int],
    prereg_platform: str,
    prereg_id: str,
    rate_limiter: AsyncLimiter,
    scopus_driver,
) -> list[PaperCandidate]:
    kwargs = dict(
        prereg_platform=prereg_platform,
        prereg_id=prereg_id,
        rate_limiter=rate_limiter,
    )
    if mod.NAME == "scopus":
        kwargs["driver_holder"] = scopus_driver
    try:
        return await mod.search_by_title_author(
            session, title, authors, from_year, **kwargs
        )
    except Exception as e:
        logger.warning(
            "%s title search failed for prereg=%s/%s: %s",
            mod.NAME, prereg_platform, prereg_id, e,
        )
        return []
