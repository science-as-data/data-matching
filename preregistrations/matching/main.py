"""Click CLI for the matching subproject.

Commands:
    match <platform> <prereg-id>...   -- one or more pre-regs by id
    match-batch --platform <p> ...    -- bulk from JSONL / Postgres / dir
    stats [--output] [--dsn]          -- file / DB candidate counts
    init-db --dsn <pg>                -- create Postgres schema
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Iterator, Optional

import aiohttp
import click
from dotenv import load_dotenv
from tqdm import tqdm

import input_loaders
import sources
from models import MatchQuery, MatchRun, PaperCandidate
from orchestrator import build_rate_limiters, match_one


load_dotenv()
logger = logging.getLogger(__name__)


def _parse_sources(value: str) -> list[str]:
    requested = [s.strip().lower() for s in value.split(",") if s.strip()]
    unknown = [s for s in requested if s not in sources.ALL_SOURCES]
    if unknown:
        raise click.BadParameter(
            f"Unknown sources: {unknown}; valid: {sources.ALL_SOURCES}"
        )
    return requested


async def _open_pg(dsn: str):
    import psycopg
    from db import ensure_schema

    conn = await psycopg.AsyncConnection.connect(dsn)
    await ensure_schema(conn)
    return conn


def _write_candidates_jsonl(
    candidates: list[PaperCandidate], path: Path, *, include_raw: bool
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c.to_dict(include_raw=include_raw), ensure_ascii=False) + "\n")


def _append_candidates_jsonl(
    candidates: list[PaperCandidate], path: Path, *, include_raw: bool
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c.to_dict(include_raw=include_raw), ensure_ascii=False) + "\n")


def _load_prereg_from_disk(platform: str, prereg_id: str, input_arg: Optional[str]) -> dict:
    """Return the sibling crawler record dict for one pre-reg id."""
    if input_arg:
        in_path = Path(input_arg)
        if in_path.is_dir():
            candidate = in_path / f"{prereg_id}.json"
            if candidate.exists():
                with candidate.open("r", encoding="utf-8") as f:
                    return json.load(f)
        elif in_path.suffix == ".jsonl":
            for rec in input_loaders.iter_jsonl(in_path):
                rid = rec.get("id") or rec.get("nct_id")
                if str(rid) == str(prereg_id):
                    return rec
            raise click.ClickException(
                f"{prereg_id} not found in {in_path}"
            )
        elif in_path.suffix == ".json":
            with in_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        raise click.ClickException(f"Cannot resolve {prereg_id} from --input {input_arg}")

    sibling = _sibling_data_dir(platform) / f"{prereg_id}.json"
    if sibling.exists():
        with sibling.open("r", encoding="utf-8") as f:
            return json.load(f)
    raise click.ClickException(
        f"Could not find pre-reg {prereg_id}: pass --input or "
        f"ensure {sibling} exists."
    )


def _sibling_data_dir(platform: str) -> Path:
    base = Path(__file__).resolve().parent.parent / platform / "data"
    return base


# --- CLI ---------------------------------------------------------------------


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Match pre-registrations to papers across OpenAlex/CORE/Scholar/Scopus."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


@cli.command()
@click.argument("platform", type=click.Choice(list(input_loaders.PLATFORMS)))
@click.argument("prereg_ids", nargs=-1, required=True)
@click.option("--source", "source_arg", default=",".join(sources.DEFAULT_SOURCES),
              help="Comma-separated source names.")
@click.option("--input", "input_arg", default=None,
              help="Path to a sibling JSONL/JSON file or directory of JSON files.")
@click.option("--output", "-o", default=lambda: os.getenv("OUTPUT_DIR", "data"))
@click.option("--include-raw/--no-include-raw", default=False)
@click.option("--min-score", type=float,
              default=lambda: float(os.getenv("DEFAULT_MIN_SCORE", "0.3")))
@click.option("--dsn", default=None, help="Postgres DSN; upsert candidates if set.")
def match(platform, prereg_ids, source_arg, input_arg, output, include_raw, min_score, dsn):
    """Match one or more pre-regs (by id) against the selected sources."""
    selected = _parse_sources(source_arg)
    out_dir = Path(output)

    async def run():
        from db import upsert_candidates as db_upsert_candidates

        rate_limiters = build_rate_limiters(selected)
        scopus_driver = await _maybe_make_scopus_driver(selected)
        conn = await _open_pg(dsn) if dsn else None
        total_cands = 0
        try:
            async with aiohttp.ClientSession() as session:
                for pid in prereg_ids:
                    record = _load_prereg_from_disk(platform, pid, input_arg)
                    query = input_loaders.from_prereg(platform, record)
                    cands = await match_one(
                        query,
                        selected_sources=selected,
                        session=session,
                        rate_limiters=rate_limiters,
                        scopus_driver=scopus_driver,
                        min_score=min_score,
                    )
                    out_path = out_dir / f"{platform}_{pid}.candidates.jsonl"
                    _write_candidates_jsonl(cands, out_path, include_raw=include_raw)
                    if conn is not None and cands:
                        await db_upsert_candidates(conn, cands, include_raw=include_raw)
                        await conn.commit()
                    total_cands += len(cands)
                    click.echo(f"[OK] {platform}/{pid}: {len(cands)} candidate(s)")
        finally:
            if scopus_driver is not None:
                scopus_driver.quit()
            if conn is not None:
                await conn.close()
        click.echo(f"Done. Wrote {total_cands} candidate(s) under {out_dir}/")

    asyncio.run(run())


@cli.command("match-batch")
@click.option("--platform", required=True, type=click.Choice(list(input_loaders.PLATFORMS)))
@click.option("--input", "input_arg", default=None,
              help="JSONL file with one record per line.")
@click.option("--input-dir", default=None,
              help="Directory containing one JSON file per record.")
@click.option("--prereg-dsn", default=None,
              help="Postgres DSN of the sibling crawler's table.")
@click.option("--source", "source_arg", default=",".join(sources.DEFAULT_SOURCES))
@click.option("--output", "-o", default=lambda: os.getenv("OUTPUT_DIR", "data"))
@click.option("--include-raw/--no-include-raw", default=False)
@click.option("--min-score", type=float,
              default=lambda: float(os.getenv("DEFAULT_MIN_SCORE", "0.3")))
@click.option("--dsn", default=None, help="Postgres DSN for paper_candidates upsert.")
@click.option("--max-concurrent-preregs", type=int,
              default=lambda: int(os.getenv("MAX_CONCURRENT_PREREGS", "4")))
@click.option("--resume/--no-resume", default=True)
@click.option("--limit", type=int, default=None)
def match_batch(
    platform, input_arg, input_dir, prereg_dsn, source_arg, output, include_raw,
    min_score, dsn, max_concurrent_preregs, resume, limit,
):
    """Match every pre-reg in an input source against selected sources."""
    selected = _parse_sources(source_arg)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{platform}_candidates_{ts}.jsonl"
    checkpoint_path = out_dir / f"match_checkpoint_{platform}.json"

    done: set[str] = set()
    if resume and checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            done = set(json.load(f))
        click.echo(f"Resuming with {len(done)} pre-regs already processed")

    async def run():
        from db import upsert_candidates as db_upsert_candidates, upsert_run as db_upsert_run

        rate_limiters = build_rate_limiters(selected)
        scopus_driver = await _maybe_make_scopus_driver(selected)
        actually_running_sources = list(selected)
        if scopus_driver is None and "scopus" in actually_running_sources:
            actually_running_sources.remove("scopus")

        run = MatchRun(
            run_id=uuid.uuid4().hex,
            prereg_platform=platform,
            sources=actually_running_sources,
            cli_args={
                "input": input_arg,
                "input_dir": input_dir,
                "prereg_dsn": bool(prereg_dsn),
                "dsn": bool(dsn),
                "source": source_arg,
                "min_score": min_score,
                "include_raw": include_raw,
                "max_concurrent_preregs": max_concurrent_preregs,
            },
        )

        conn = await _open_pg(dsn) if dsn else None
        sem = asyncio.Semaphore(max_concurrent_preregs)

        prereg_count = 0
        candidate_count = 0

        async def process(query: MatchQuery) -> tuple[str, list[PaperCandidate]]:
            async with sem:
                cands = await match_one(
                    query,
                    selected_sources=actually_running_sources,
                    session=session,
                    rate_limiters=rate_limiters,
                    scopus_driver=scopus_driver,
                    min_score=min_score,
                )
                return (query.prereg_id, cands)

        try:
            async with aiohttp.ClientSession() as session:
                prereg_dsn_conn = None
                if prereg_dsn:
                    import psycopg
                    prereg_dsn_conn = await psycopg.AsyncConnection.connect(prereg_dsn)

                tasks: list[asyncio.Task] = []
                async for query in _stream_queries(
                    platform, input_arg, input_dir, prereg_dsn_conn, done, limit,
                ):
                    prereg_count += 1
                    tasks.append(asyncio.create_task(process(query)))

                with tqdm(total=len(tasks), desc=f"match-batch {platform}") as bar:
                    for finished in asyncio.as_completed(tasks):
                        prereg_id, cands = await finished
                        candidate_count += len(cands)
                        _append_candidates_jsonl(cands, out_path, include_raw=include_raw)
                        if conn is not None and cands:
                            await db_upsert_candidates(conn, cands, include_raw=include_raw)
                            await conn.commit()
                        done.add(prereg_id)
                        with checkpoint_path.open("w", encoding="utf-8") as f:
                            json.dump(sorted(done), f)
                        bar.update(1)

                if prereg_dsn_conn is not None:
                    await prereg_dsn_conn.close()
        finally:
            if scopus_driver is not None:
                scopus_driver.quit()
            run.finished_at = datetime.utcnow()
            run.prereg_count = prereg_count
            run.candidate_count = candidate_count
            run_path = out_dir / f"run_{run.run_id}.json"
            with run_path.open("w", encoding="utf-8") as f:
                json.dump(run.to_dict(), f, indent=2)
            if conn is not None:
                await db_upsert_run(conn, run)
                await conn.close()

        click.echo(
            f"Done. {prereg_count} pre-regs processed, "
            f"{candidate_count} candidates written to {out_path}"
        )

    asyncio.run(run())


@cli.command()
@click.option("--output", "-o", default=lambda: os.getenv("OUTPUT_DIR", "data"))
@click.option("--dsn", default=None)
def stats(output, dsn):
    """Show counts of candidate files in --output and (optionally) Postgres rows."""
    out_dir = Path(output)
    files = sorted(out_dir.glob("*candidates*.jsonl")) if out_dir.exists() else []
    total_lines = 0
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            total_lines += sum(1 for _ in f)
    click.echo(f"[files] {len(files)} candidate JSONL file(s) under {out_dir}/")
    click.echo(f"[files] {total_lines} total candidate row(s)")

    if dsn:
        async def run():
            from db import count_candidates, count_by_source
            conn = await _open_pg(dsn)
            try:
                total = await count_candidates(conn)
                per_source = await count_by_source(conn)
            finally:
                await conn.close()
            click.echo(f"[pg] {total} total candidates")
            for s, n in per_source:
                click.echo(f"[pg]   {s}: {n}")

        asyncio.run(run())


@cli.command("init-db")
@click.option("--dsn", required=True)
def init_db(dsn):
    """Create the paper_candidates and match_runs tables (idempotent)."""
    async def run():
        conn = await _open_pg(dsn)
        await conn.close()
        click.echo(f"[OK] Schema ensured on {dsn}")

    asyncio.run(run())


# --- Helpers ------------------------------------------------------------------


async def _stream_queries(
    platform: str,
    input_arg: Optional[str],
    input_dir: Optional[str],
    prereg_dsn_conn,
    done: set[str],
    limit: Optional[int],
) -> AsyncIterator[MatchQuery]:
    count = 0
    if input_arg:
        for rec in input_loaders.iter_jsonl(Path(input_arg)):
            q = input_loaders.from_prereg(platform, rec)
            if q.prereg_id in done:
                continue
            yield q
            count += 1
            if limit and count >= limit:
                return
        return
    if input_dir:
        for rec in input_loaders.iter_json_dir(Path(input_dir)):
            q = input_loaders.from_prereg(platform, rec)
            if q.prereg_id in done:
                continue
            yield q
            count += 1
            if limit and count >= limit:
                return
        return
    if prereg_dsn_conn is not None:
        async for rec in input_loaders.iter_postgres(platform, prereg_dsn_conn):
            q = input_loaders.from_prereg(platform, rec)
            if q.prereg_id in done:
                continue
            yield q
            count += 1
            if limit and count >= limit:
                return
        return
    raise click.ClickException(
        "Provide --input, --input-dir, or --prereg-dsn to source pre-regs."
    )


async def _maybe_make_scopus_driver(selected_sources: list[str]):
    if "scopus" not in selected_sources:
        return None
    try:
        from sources.scopus import ScopusUnavailable, make_driver
        return await make_driver()
    except ScopusUnavailable as e:
        click.echo(f"[SKIP] scopus: {e}")
        return None
    except Exception as e:
        click.echo(f"[SKIP] scopus: driver setup failed: {e}")
        return None


if __name__ == "__main__":
    cli()
