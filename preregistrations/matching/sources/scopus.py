"""Scopus adapter via headless Selenium.

Auth is cookie-injection only -- the user exports a JSON cookie jar from a
logged-in browser session (institutional / EZproxy) and points
SCOPUS_COOKIE_FILE at it. The adapter loads the cookies into a fresh
ChromeDriver, runs a canary search to confirm we're not bounced to login,
then re-uses the driver for the rest of the run.

The driver is created once (in `main.py`'s match-batch) and passed in to
each call. All driver calls run via `asyncio.to_thread`; an asyncio lock
serializes Scopus calls since Chrome is single-threaded.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import urllib.parse
from typing import Optional

from aiolimiter import AsyncLimiter

from models import MatchMethod, PaperCandidate, method_for_identifier_scheme


NAME = "scopus"
SUPPORTS_FULLTEXT_ID_SEARCH = False  # Scopus search is mostly bibliographic, not full text
DEFAULT_RATE = 0.5

RESULTS_BASE = "https://www.scopus.com/results/results.uri"
CANARY_QUERY = "TITLE-ABS-KEY ( probability )"

logger = logging.getLogger(__name__)


class ScopusUnavailable(RuntimeError):
    """Raised at driver-creation time when auth/canary fails."""


async def make_driver(*, headless: Optional[bool] = None):
    """Create a Selenium driver with cookies loaded; raise if canary fails.

    Returned object has both the driver and an `asyncio.Lock` attached so
    callers can serialize navigation per-driver.
    """
    if headless is None:
        headless = (os.getenv("SCOPUS_HEADLESS") or "true").lower() != "false"
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager
    except ImportError as e:
        raise ScopusUnavailable(f"selenium/webdriver-manager not installed: {e}")

    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1280,1024")

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=opts)

    cookie_file = os.getenv("SCOPUS_COOKIE_FILE")
    if not cookie_file:
        driver.quit()
        raise ScopusUnavailable("SCOPUS_COOKIE_FILE not set")
    if not os.path.exists(cookie_file):
        driver.quit()
        raise ScopusUnavailable(f"cookie file {cookie_file} does not exist")

    try:
        await asyncio.to_thread(_load_cookies_and_canary, driver, cookie_file)
    except Exception:
        driver.quit()
        raise

    holder = _DriverHolder(driver=driver, lock=asyncio.Lock())
    return holder


class _DriverHolder:
    def __init__(self, driver, lock: asyncio.Lock):
        self.driver = driver
        self.lock = lock

    def quit(self) -> None:
        try:
            self.driver.quit()
        except Exception:
            pass


def _load_cookies_and_canary(driver, cookie_file: str) -> None:
    driver.get("https://www.scopus.com/")
    with open(cookie_file, "r", encoding="utf-8") as f:
        cookies = json.load(f)
    for c in cookies:
        cookie = {k: v for k, v in c.items() if k in {
            "name", "value", "domain", "path", "secure", "httpOnly", "expiry", "expirationDate"
        }}
        if "expirationDate" in cookie and "expiry" not in cookie:
            cookie["expiry"] = int(cookie["expirationDate"])
            del cookie["expirationDate"]
        try:
            driver.add_cookie(cookie)
        except Exception as e:
            logger.debug("Skipped cookie %s: %s", cookie.get("name"), e)
    # Canary: a basic search; if the response page is the login form, we fail.
    driver.get(_build_results_url(CANARY_QUERY))
    page_source = driver.page_source.lower()
    if "shibboleth" in page_source or "sign in" in page_source and "results" not in page_source:
        raise ScopusUnavailable("canary search redirected to login")


def _build_results_url(query: str) -> str:
    params = {
        "src": "s",
        "st1": query,
        "sid": "matching",
        "sot": "b",
        "sdt": "b",
        "sl": str(len(query) + 1),
        "s": query,
    }
    return RESULTS_BASE + "?" + urllib.parse.urlencode(params)


async def search_by_identifier(
    session,  # ignored
    scheme: str,
    value: str,
    *,
    prereg_platform: str,
    prereg_id: str,
    driver_holder: Optional[_DriverHolder],
    from_date: Optional[str] = None,
    rate_limiter: AsyncLimiter,
    retry_budget: int = 3,
) -> list[PaperCandidate]:
    if driver_holder is None:
        return []
    method = method_for_identifier_scheme(scheme)
    if scheme == "doi":
        q = f'DOI ( "{value}" )'
    else:
        # Identifier full-text isn't really a thing in Scopus; do a TITLE-ABS-KEY search.
        q = f'TITLE-ABS-KEY ( "{value}" )'
    return await _navigate_and_parse(
        driver_holder, q, prereg_platform, prereg_id, method, rate_limiter
    )


async def search_by_title_author(
    session,  # ignored
    title: str,
    authors: list[str],
    from_year: Optional[int],
    *,
    prereg_platform: str,
    prereg_id: str,
    driver_holder: Optional[_DriverHolder],
    rate_limiter: AsyncLimiter,
    retry_budget: int = 3,
) -> list[PaperCandidate]:
    if driver_holder is None:
        return []
    method = MatchMethod.TITLE_AUTHOR if authors else MatchMethod.TITLE_YEAR
    safe_title = title.replace('"', '')
    parts = [f'TITLE ( "{safe_title}" )']
    if authors:
        parts.append(f'AUTHOR-NAME ( "{authors[0]}" )')
    if from_year:
        parts.append(f"PUBYEAR > {from_year - 1}")
    q = " AND ".join(parts)
    return await _navigate_and_parse(
        driver_holder, q, prereg_platform, prereg_id, method, rate_limiter
    )


async def _navigate_and_parse(
    driver_holder: _DriverHolder,
    query: str,
    prereg_platform: str,
    prereg_id: str,
    method: str,
    rate_limiter: AsyncLimiter,
) -> list[PaperCandidate]:
    async with rate_limiter:
        async with driver_holder.lock:
            html = await asyncio.to_thread(_fetch_results_html, driver_holder.driver, query)
    return parse_results_html(html, prereg_platform, prereg_id, method=method, query_string=query)


def _fetch_results_html(driver, query: str) -> str:
    driver.get(_build_results_url(query))
    return driver.page_source


def parse_results_html(
    html: str,
    prereg_platform: str,
    prereg_id: str,
    *,
    method: str,
    query_string: str,
) -> list[PaperCandidate]:
    """Pure HTML parser over the Scopus results table. Tested offline."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    rows = soup.select("tr.searchArea, tr.resultDataRow, li.SearchResults-module__resultItem___")
    out: list[PaperCandidate] = []
    for row in rows:
        title_a = (
            row.select_one("a.ddmDocTitle")
            or row.select_one("h3 a")
            or row.select_one("a[data-testid='result-list-title']")
        )
        if not title_a:
            continue
        title = title_a.get_text(strip=True)
        href = title_a.get("href")
        eid = None
        if href and "eid=" in href:
            for piece in href.split("&"):
                if piece.startswith("eid=") or "?eid=" in piece:
                    eid = piece.split("eid=", 1)[1]
                    break
        if eid is None:
            data_eid = row.get("data-eid") or title_a.get("data-eid")
            eid = data_eid
        source_paper_id = eid or hashlib.sha1(
            (href or title or query_string).encode("utf-8")
        ).hexdigest()[:16]

        authors_cell = row.select_one(".author-list, .ddmAuthorsList, td.dataItem div.author")
        authors: list[str] = []
        if authors_cell:
            authors = [
                a.get_text(strip=True)
                for a in authors_cell.select("a, span.author")
                if a.get_text(strip=True)
            ]
            if not authors:
                authors = [
                    p.strip() for p in authors_cell.get_text(",", strip=True).split(",") if p.strip()
                ]

        year_node = row.select_one(".dataYear, td.dataYear, span.year")
        year = None
        if year_node:
            yt = year_node.get_text(strip=True)
            try:
                year = int(yt[:4])
            except (ValueError, TypeError):
                year = None

        venue_node = row.select_one(".source-title, td.sourceTitle, span.sourcetitle")
        venue = venue_node.get_text(strip=True) if venue_node else None

        doi_node = row.select_one("a[href*='doi.org']")
        doi = None
        if doi_node and doi_node.get("href"):
            doi = doi_node["href"].split("doi.org/", 1)[-1].lower() or None

        out.append(PaperCandidate(
            prereg_platform=prereg_platform,
            prereg_id=prereg_id,
            source=NAME,
            source_paper_id=str(source_paper_id),
            doi=doi,
            title=title,
            authors=authors,
            publication_year=year,
            venue=venue,
            paper_url=(href if href and href.startswith("http") else (
                f"https://www.scopus.com{href}" if href else None
            )),
            pdf_url=None,
            match_method=method,
            query_string=query_string,
            raw={"href": href, "eid": eid},
        ))
    return out
