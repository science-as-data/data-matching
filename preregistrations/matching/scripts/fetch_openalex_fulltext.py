"""Fetch open-access full-text PDFs for AEA RCT + AsPredicted positives.

Positives come from match-batch JSONL using the same definition as
[training/build_labels.py](../training/build_labels.py):
  - AEA RCT      : match_method == 'identifier_fulltext_aea_rct' AND score >= 0.95
  - AsPredicted  : match_method in {'title_author','title_year'} AND score >= 0.95

All positives in the current runs come from the `openalex` source, so each
positive carries an OpenAlex Work ID (`W...`) in `source_paper_id`. The
script:

  Stage 1 (manifest): for each unique W-id, re-fetch the Work from the
      OpenAlex API to pull fresh OA locations, and pick the best PDF URL
      with the priority: best_oa_location.pdf_url > any locations[*].pdf_url
      > open_access.oa_url ending in .pdf.

  Stage 2 (download): GET each chosen PDF URL with a polite UA / Accept,
      save to {OUT}/pdfs/{W-id}.pdf, record HTTP status + bytes in the
      manifest.

Run idempotently — resumes from the existing manifest, skips already-
downloaded PDFs, retries 5xx with exponential backoff.

Usage (from matching/):
    python scripts/fetch_openalex_fulltext.py --stage manifest
    python scripts/fetch_openalex_fulltext.py --stage download
    python scripts/fetch_openalex_fulltext.py --stage all   # default
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Iterable, Optional

import aiohttp
from aiolimiter import AsyncLimiter
from dotenv import load_dotenv
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


SCRIPT_DIR = Path(__file__).resolve().parent
MATCHING_DIR = SCRIPT_DIR.parent
DEFAULT_OUT = MATCHING_DIR / "data" / "fulltext"

POSITIVE_THRESHOLD = 0.95
POSITIVE_METHODS = {
    "aea-rct": {"identifier_fulltext_aea_rct"},
    "aspredicted": {"title_author", "title_year"},
}

DEFAULT_INPUTS = {
    "aea-rct": MATCHING_DIR / "data" / "run_aea_full"
        / "aea-rct_candidates_20260516_210553.jsonl",
    "aspredicted": MATCHING_DIR / "data" / "run_aspredicted_full"
        / "aspredicted_candidates_20260517_143300.jsonl",
}

OPENALEX_API = "https://api.openalex.org/works"
USER_AGENT = "study-preregistrations-fulltext/0.1 (mailto:{email})"
SELECT_FIELDS = ",".join([
    "id", "doi", "title", "publication_year", "type",
    "open_access", "best_oa_location", "primary_location", "locations",
])

logger = logging.getLogger("fetch_openalex_fulltext")


# --- Positives discovery -----------------------------------------------------


def iter_positives(path: Path, methods: set[str]) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source") != "openalex":
                continue
            if r.get("match_method") not in methods:
                continue
            try:
                score = float(r.get("match_score", 0.0))
            except (TypeError, ValueError):
                continue
            if score < POSITIVE_THRESHOLD:
                continue
            yield r


def collect_positives(inputs: dict[str, Path]) -> dict[str, dict]:
    """Return {work_id: {work_id, doi, title, year, prereg_refs:[...]}}."""
    works: dict[str, dict] = {}
    for platform, path in inputs.items():
        methods = POSITIVE_METHODS[platform]
        if not path.exists():
            logger.warning("input missing: %s", path)
            continue
        for r in iter_positives(path, methods):
            wid = r["source_paper_id"]
            entry = works.setdefault(wid, {
                "work_id": wid,
                "doi": r.get("doi"),
                "title": r.get("title"),
                "publication_year": r.get("publication_year"),
                "prereg_refs": [],
            })
            entry["prereg_refs"].append({
                "platform": platform,
                "prereg_id": r["prereg_id"],
                "match_method": r.get("match_method"),
                "match_score": r.get("match_score"),
            })
    return works


# --- Stage 1: OpenAlex Work fetch -------------------------------------------


def _headers(email: Optional[str], api_key: Optional[str]) -> dict:
    h = {
        "User-Agent": USER_AGENT.format(email=email or "anonymous"),
        "Accept": "application/json",
    }
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


async def fetch_work(
    session: aiohttp.ClientSession,
    wid: str,
    *,
    headers: dict,
    rate_limiter: AsyncLimiter,
    mailto: Optional[str],
) -> Optional[dict]:
    url = f"{OPENALEX_API}/{wid}"
    params = {"select": SELECT_FIELDS}
    if mailto:
        params["mailto"] = mailto
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((aiohttp.ClientError, TimeoutError)),
        reraise=True,
    ):
        with attempt:
            async with rate_limiter:
                async with session.get(url, params=params, headers=headers) as resp:
                    if resp.status == 404:
                        return None
                    if resp.status == 429:
                        # surface to caller as a hard stop — daily budget hit
                        raise RuntimeError(f"OpenAlex 429 on {wid}; budget likely exhausted")
                    if resp.status != 200:
                        body = await resp.text()
                        raise aiohttp.ClientError(
                            f"GET {url} -> {resp.status}: {body[:200]}"
                        )
                    return await resp.json()
    return None


def pick_pdf_url(work: dict) -> tuple[Optional[str], str]:
    """Return (pdf_url, source_label)."""
    best = work.get("best_oa_location") or {}
    if isinstance(best, dict) and best.get("pdf_url"):
        return best["pdf_url"], "best_oa_location.pdf_url"
    for loc in (work.get("locations") or []):
        if isinstance(loc, dict) and loc.get("pdf_url"):
            return loc["pdf_url"], "locations[*].pdf_url"
    oa = work.get("open_access") or {}
    oa_url = oa.get("oa_url") if isinstance(oa, dict) else None
    if oa_url and oa_url.lower().endswith(".pdf"):
        return oa_url, "open_access.oa_url(.pdf)"
    return None, ""


def landing_url(work: dict) -> Optional[str]:
    best = work.get("best_oa_location") or {}
    if isinstance(best, dict) and best.get("landing_page_url"):
        return best["landing_page_url"]
    oa = work.get("open_access") or {}
    return oa.get("oa_url") if isinstance(oa, dict) else None


async def stage_manifest(
    works: dict[str, dict],
    *,
    out_path: Path,
    rps: float,
    email: Optional[str],
    api_key: Optional[str],
    resume: bool,
) -> None:
    headers = _headers(email, api_key)
    rate_limiter = AsyncLimiter(rps, 1) if rps >= 1 else AsyncLimiter(1, 1 / rps)

    done: set[str] = set()
    if resume and out_path.exists():
        with out_path.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["work_id"])
                except Exception:
                    pass
        logger.info("resuming: %d works already in manifest", len(done))

    pending = [w for wid, w in works.items() if wid not in done]
    if not pending:
        logger.info("manifest stage: nothing to do")
        return

    logger.info("manifest stage: fetching %d works at %.1f rps", len(pending), rps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=60)

    sem = asyncio.Semaphore(8)
    written = 0

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def one(entry: dict) -> Optional[dict]:
            async with sem:
                wid = entry["work_id"]
                try:
                    work = await fetch_work(
                        session, wid,
                        headers=headers, rate_limiter=rate_limiter, mailto=email,
                    )
                except Exception as e:
                    logger.warning("fetch %s failed: %s", wid, e)
                    return {
                        "work_id": wid,
                        "doi": entry.get("doi"),
                        "title": entry.get("title"),
                        "publication_year": entry.get("publication_year"),
                        "prereg_refs": entry["prereg_refs"],
                        "error": str(e),
                    }
                if work is None:
                    return {
                        "work_id": wid,
                        "doi": entry.get("doi"),
                        "title": entry.get("title"),
                        "publication_year": entry.get("publication_year"),
                        "prereg_refs": entry["prereg_refs"],
                        "error": "404",
                    }
                pdf_url, pdf_src = pick_pdf_url(work)
                oa = work.get("open_access") or {}
                return {
                    "work_id": wid,
                    "doi": (work.get("doi") or entry.get("doi") or "").replace(
                        "https://doi.org/", ""
                    ).replace("http://doi.org/", "").lower() or None,
                    "title": work.get("title") or entry.get("title"),
                    "publication_year": work.get("publication_year")
                        or entry.get("publication_year"),
                    "type": work.get("type"),
                    "is_oa": bool(oa.get("is_oa")),
                    "oa_status": oa.get("oa_status"),
                    "pdf_url": pdf_url,
                    "pdf_source": pdf_src,
                    "landing_url": landing_url(work),
                    "n_locations": len(work.get("locations") or []),
                    "prereg_refs": entry["prereg_refs"],
                }

        # Stream results as they arrive; abort cleanly on RuntimeError (budget).
        coros = [asyncio.create_task(one(e)) for e in pending]
        with out_path.open("a") as f:
            try:
                for fut in asyncio.as_completed(coros):
                    rec = await fut
                    if rec is None:
                        continue
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    written += 1
                    if written % 50 == 0:
                        logger.info("  manifest: %d / %d", written, len(pending))
            except Exception as e:
                logger.error("manifest aborted: %s", e)
                for c in coros:
                    c.cancel()
                raise

    logger.info("manifest stage: wrote %d new rows -> %s", written, out_path)


# --- Stage 2: PDF download ---------------------------------------------------


async def download_pdf(
    session: aiohttp.ClientSession,
    url: str,
    dest: Path,
    *,
    rate_limiter: AsyncLimiter,
) -> tuple[int, int, str]:
    """Return (http_status, bytes_written, content_type)."""
    headers = {
        "User-Agent": "Mozilla/5.0 (study-preregistrations-fulltext/0.1)",
        "Accept": "application/pdf,*/*;q=0.8",
    }
    async with rate_limiter:
        async with session.get(url, headers=headers, allow_redirects=True) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if resp.status != 200:
                return resp.status, 0, ctype
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            n = 0
            with tmp.open("wb") as f:
                async for chunk in resp.content.iter_chunked(1 << 15):
                    f.write(chunk)
                    n += len(chunk)
            tmp.rename(dest)
            return 200, n, ctype


async def stage_download(
    manifest_path: Path,
    *,
    pdf_dir: Path,
    log_path: Path,
    rps: float,
    max_concurrent: int,
) -> None:
    if not manifest_path.exists():
        raise SystemExit(f"manifest not found: {manifest_path} (run --stage manifest first)")

    entries: list[dict] = []
    with manifest_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("pdf_url"):
                entries.append(r)
    logger.info("download stage: %d entries have a pdf_url", len(entries))

    done: dict[str, dict] = {}
    if log_path.exists():
        with log_path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done[rec["work_id"]] = rec
                except Exception:
                    pass

    pdf_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rate_limiter = AsyncLimiter(rps, 1) if rps >= 1 else AsyncLimiter(1, 1 / rps)
    sem = asyncio.Semaphore(max_concurrent)
    timeout = aiohttp.ClientTimeout(total=120)

    pending = []
    for e in entries:
        wid = e["work_id"]
        dest = pdf_dir / f"{wid}.pdf"
        if wid in done and (done[wid].get("status") == 200 or dest.exists()):
            continue
        pending.append((e, dest))
    logger.info("download stage: %d to fetch (%d already downloaded)",
                len(pending), len(entries) - len(pending))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def one(entry: dict, dest: Path) -> dict:
            async with sem:
                wid = entry["work_id"]
                url = entry["pdf_url"]
                try:
                    status, n, ctype = await download_pdf(
                        session, url, dest, rate_limiter=rate_limiter,
                    )
                    return {
                        "work_id": wid,
                        "pdf_url": url,
                        "status": status,
                        "bytes": n,
                        "content_type": ctype,
                        "path": str(dest) if status == 200 else None,
                    }
                except Exception as e:
                    return {
                        "work_id": wid,
                        "pdf_url": url,
                        "status": -1,
                        "bytes": 0,
                        "content_type": "",
                        "path": None,
                        "error": str(e),
                    }

        coros = [asyncio.create_task(one(e, d)) for (e, d) in pending]
        ok = err = 0
        with log_path.open("a") as f:
            for fut in asyncio.as_completed(coros):
                rec = await fut
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if rec["status"] == 200:
                    ok += 1
                else:
                    err += 1
                if (ok + err) % 25 == 0:
                    logger.info("  download: %d ok, %d err / %d", ok, err, len(pending))
    logger.info("download stage: %d ok, %d err", ok, err)


# --- CLI ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--stage", choices=["manifest", "download", "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="output dir; manifest.jsonl + download.log + pdfs/")
    ap.add_argument("--aea", type=Path, default=DEFAULT_INPUTS["aea-rct"])
    ap.add_argument("--asp", type=Path, default=DEFAULT_INPUTS["aspredicted"])
    ap.add_argument("--openalex-rps", type=float, default=8.0)
    ap.add_argument("--download-rps", type=float, default=4.0)
    ap.add_argument("--max-concurrent-downloads", type=int, default=8)
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore existing manifest, refetch everything")
    return ap.parse_args()


async def amain(args: argparse.Namespace) -> None:
    load_dotenv(MATCHING_DIR / ".env")
    email = os.getenv("OPENALEX_EMAIL")
    api_key = os.getenv("OPENALEX_API_KEY")

    inputs = {"aea-rct": args.aea, "aspredicted": args.asp}
    works = collect_positives(inputs)
    logger.info("positives: %d unique OpenAlex works across %d input rows",
                len(works), sum(len(w["prereg_refs"]) for w in works.values()))

    manifest_path = args.out / "manifest.jsonl"
    pdf_dir = args.out / "pdfs"
    log_path = args.out / "download.log"

    if args.stage in ("manifest", "all"):
        await stage_manifest(
            works,
            out_path=manifest_path,
            rps=args.openalex_rps,
            email=email,
            api_key=api_key,
            resume=not args.no_resume,
        )

    if args.stage in ("download", "all"):
        await stage_download(
            manifest_path,
            pdf_dir=pdf_dir,
            log_path=log_path,
            rps=args.download_rps,
            max_concurrent=args.max_concurrent_downloads,
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
