"""SerpAPI Google web search probe for AsPredicted URL citation.

For a random sample of AsPredicted pre-regs, run Google search for
`"aspredicted.org/<slug>"` (quoted exact-phrase) via SerpAPI and record
the organic results. Used to:
  - measure how often the prereg URL is actually cited in indexed pages
  - build an independent label channel (papers found here are positives
    independent of OpenAlex's fulltext-search rule)

Output JSONL: one row per pre-reg with the top-N organic_results trimmed
to {title, link, snippet, position}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import aiohttp
from aiolimiter import AsyncLimiter
from asyncio import Semaphore

from .heartbeat import Heartbeat, log_event


SERPAPI_URL = "https://serpapi.com/search.json"


def sample_aspredicted_ids(n: int, offset: int = 0,
                           dsn: str = "postgresql:///aspredicted") -> list[str]:
    """Pull N IDs ordered by md5(id) so the sample is deterministic but
    disjoint between calls when `offset` differs.
    """
    sql = (f"SELECT id FROM ("
           f"  SELECT DISTINCT id FROM aspredicted_registrations"
           f") t ORDER BY md5(id) OFFSET {offset} LIMIT {n};")
    out = subprocess.check_output(
        ["psql", "-d", "aspredicted", "-tAc", sql], text=True)
    return [s.strip() for s in out.splitlines() if s.strip()]


async def query_one(session: aiohttp.ClientSession, slug: str, api_key: str,
                    top_n: int = 5,
                    rate_limiter: Optional[AsyncLimiter] = None) -> dict:
    """One SerpAPI Google search for `"aspredicted.org/<slug>"`."""
    params = {
        "engine": "google",
        "q": f'"aspredicted.org/{slug}"',
        "api_key": api_key,
        "num": "10",
    }
    if rate_limiter is not None:
        async with rate_limiter:
            return await _do_get(session, params, slug, top_n)
    return await _do_get(session, params, slug, top_n)


async def _do_get(session, params, slug, top_n):
    async with session.get(SERPAPI_URL, params=params) as r:
        if r.status != 200:
            return {"id": slug, "status": r.status, "results": []}
        data = await r.json()
        organic = data.get("organic_results") or []
        return {
            "id": slug,
            "status": 200,
            "n_total": len(organic),
            "results": [
                {
                    "position": x.get("position"),
                    "title": x.get("title"),
                    "link": x.get("link"),
                    "snippet": x.get("snippet"),
                    "source": x.get("source"),
                }
                for x in organic[:top_n]
            ],
        }


def _load_failed_ids(jsonl_path: Path) -> list[str]:
    """Re-extract IDs that didn't get a 200 from a prior probe run."""
    out = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("status") != 200:
                out.append(r["id"])
    return out


async def main_async(n_sample: int, offset: int, out_path: Path,
                     log_path: Path, concurrency: int, top_n: int,
                     ids_from_failed: Optional[Path] = None,
                     per_hour_limit: Optional[int] = None) -> dict:
    api_key = os.getenv("SERPAPI_KEY")
    if not api_key:
        raise SystemExit("SERPAPI_KEY not set (load matching/.env first)")

    if ids_from_failed:
        ids = _load_failed_ids(ids_from_failed)
    else:
        ids = sample_aspredicted_ids(n_sample, offset=offset)

    rate_limiter = None
    if per_hour_limit:
        # 1 token per (3600/limit) seconds -- pacing under the hourly cap.
        rate_limiter = AsyncLimiter(1, 3600.0 / per_hour_limit)

    hb = Heartbeat("serpapi_probe", log_path, interval_sec=900)
    hb.start()
    t0 = time.time()
    summary: dict = {}
    try:
        hb.tick({"stage": "start", "n_sample": len(ids), "offset": offset,
                 "per_hour_limit": per_hour_limit,
                 "resumed_from": str(ids_from_failed) if ids_from_failed else None})
        sem = Semaphore(concurrency)
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=60)) as session:
            async def bounded(slug: str) -> dict:
                async with sem:
                    return await query_one(session, slug, api_key,
                                           top_n=top_n,
                                           rate_limiter=rate_limiter)
            results: list[dict] = []
            done = 0
            tasks = [asyncio.create_task(bounded(s)) for s in ids]
            for fut in asyncio.as_completed(tasks):
                r = await fut
                results.append(r)
                done += 1
                if done % 25 == 0:
                    hb.tick({"stage": "running", "done": done, "total": len(ids)})

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in sorted(results, key=lambda x: x["id"]):
                f.write(json.dumps(r) + "\n")

        n_ok = sum(1 for r in results if r["status"] == 200)
        n_hit = sum(1 for r in results if r["status"] == 200
                    and (r.get("n_total") or 0) > 0)
        summary = {
            "n_sample": len(ids),
            "n_ok": n_ok,
            "n_hit": n_hit,
            "hit_rate_pct": round(100 * n_hit / max(n_ok, 1), 1),
            "elapsed_sec": round(time.time() - t0, 1),
            "out": str(out_path),
        }
        log_event(log_path, "summary", **summary)
    finally:
        hb.stop({"stage": "done", **summary})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--offset", type=int, default=200,
                    help="md5 ordering offset (use a value larger than prior "
                         "probe LIMITs to get a disjoint sample)")
    ap.add_argument("--out", type=Path,
                    default=Path("data/aspredicted_serpapi_probe.jsonl"))
    ap.add_argument("--log", type=Path,
                    default=Path("training/logs/serpapi_probe.log"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--ids-from-failed", type=Path, default=None,
                    help="Re-query only IDs whose status != 200 in this prior probe JSONL")
    ap.add_argument("--per-hour-limit", type=int, default=None,
                    help="Cap on calls per hour (paces via AsyncLimiter)")
    args = ap.parse_args()
    s = asyncio.run(main_async(args.n, args.offset, args.out, args.log,
                               args.concurrency, args.top_n,
                               ids_from_failed=args.ids_from_failed,
                               per_hour_limit=args.per_hour_limit))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
