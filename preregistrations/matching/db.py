"""Postgres persistence for `PaperCandidate` and `MatchRun`.

Async psycopg3, idempotent schema, composite PK on (prereg_platform,
prereg_id, source, source_paper_id) so re-runs update in place.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    import psycopg
    from models import MatchRun, PaperCandidate


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS paper_candidates (
    prereg_platform   TEXT NOT NULL,
    prereg_id         TEXT NOT NULL,
    source            TEXT NOT NULL,
    source_paper_id   TEXT NOT NULL,
    doi               TEXT,
    title             TEXT,
    authors           JSONB,
    publication_year  INT,
    venue             TEXT,
    paper_url         TEXT,
    pdf_url           TEXT,
    match_method      TEXT NOT NULL,
    match_score       REAL NOT NULL,
    score_components  JSONB,
    cluster_key       TEXT,
    query_string      TEXT,
    raw               JSONB,
    fetched_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (prereg_platform, prereg_id, source, source_paper_id)
);

CREATE INDEX IF NOT EXISTS paper_candidates_prereg_idx
    ON paper_candidates (prereg_platform, prereg_id);
CREATE INDEX IF NOT EXISTS paper_candidates_doi_idx
    ON paper_candidates (doi) WHERE doi IS NOT NULL;
CREATE INDEX IF NOT EXISTS paper_candidates_source_idx
    ON paper_candidates (source);
CREATE INDEX IF NOT EXISTS paper_candidates_cluster_idx
    ON paper_candidates (cluster_key);
CREATE INDEX IF NOT EXISTS paper_candidates_score_idx
    ON paper_candidates (match_score DESC);

CREATE TABLE IF NOT EXISTS match_runs (
    run_id            TEXT PRIMARY KEY,
    prereg_platform   TEXT NOT NULL,
    sources           JSONB NOT NULL,
    prereg_count      INT NOT NULL,
    candidate_count   INT NOT NULL,
    started_at        TIMESTAMPTZ NOT NULL,
    finished_at       TIMESTAMPTZ,
    cli_args          JSONB
);
"""


UPSERT_SQL = """
INSERT INTO paper_candidates (
    prereg_platform, prereg_id, source, source_paper_id,
    doi, title, authors, publication_year,
    venue, paper_url, pdf_url,
    match_method, match_score, score_components,
    cluster_key, query_string, raw, fetched_at
) VALUES (
    %(prereg_platform)s, %(prereg_id)s, %(source)s, %(source_paper_id)s,
    %(doi)s, %(title)s, %(authors)s, %(publication_year)s,
    %(venue)s, %(paper_url)s, %(pdf_url)s,
    %(match_method)s, %(match_score)s, %(score_components)s,
    %(cluster_key)s, %(query_string)s, %(raw)s, %(fetched_at)s
)
ON CONFLICT (prereg_platform, prereg_id, source, source_paper_id) DO UPDATE SET
    doi = EXCLUDED.doi,
    title = EXCLUDED.title,
    authors = EXCLUDED.authors,
    publication_year = EXCLUDED.publication_year,
    venue = EXCLUDED.venue,
    paper_url = EXCLUDED.paper_url,
    pdf_url = EXCLUDED.pdf_url,
    match_method = EXCLUDED.match_method,
    match_score = EXCLUDED.match_score,
    score_components = EXCLUDED.score_components,
    cluster_key = EXCLUDED.cluster_key,
    query_string = EXCLUDED.query_string,
    raw = EXCLUDED.raw,
    fetched_at = EXCLUDED.fetched_at
"""


RUN_INSERT_SQL = """
INSERT INTO match_runs (
    run_id, prereg_platform, sources, prereg_count, candidate_count,
    started_at, finished_at, cli_args
) VALUES (
    %(run_id)s, %(prereg_platform)s, %(sources)s, %(prereg_count)s, %(candidate_count)s,
    %(started_at)s, %(finished_at)s, %(cli_args)s
)
ON CONFLICT (run_id) DO UPDATE SET
    prereg_count = EXCLUDED.prereg_count,
    candidate_count = EXCLUDED.candidate_count,
    finished_at = EXCLUDED.finished_at
"""


def candidate_to_params(cand: "PaperCandidate", *, include_raw: bool) -> dict:
    return {
        "prereg_platform": cand.prereg_platform,
        "prereg_id": cand.prereg_id,
        "source": cand.source,
        "source_paper_id": cand.source_paper_id,
        "doi": cand.doi,
        "title": cand.title,
        "authors": json.dumps(list(cand.authors)),
        "publication_year": cand.publication_year,
        "venue": cand.venue,
        "paper_url": cand.paper_url,
        "pdf_url": cand.pdf_url,
        "match_method": cand.match_method,
        "match_score": cand.match_score,
        "score_components": json.dumps(dict(cand.score_components)),
        "cluster_key": cand.cluster_key,
        "query_string": cand.query_string,
        "raw": json.dumps(cand.raw) if (include_raw and cand.raw is not None) else None,
        "fetched_at": cand.fetched_at,
    }


def run_to_params(run: "MatchRun") -> dict:
    return {
        "run_id": run.run_id,
        "prereg_platform": run.prereg_platform,
        "sources": json.dumps(list(run.sources)),
        "prereg_count": run.prereg_count,
        "candidate_count": run.candidate_count,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "cli_args": json.dumps(dict(run.cli_args)),
    }


async def ensure_schema(conn) -> None:
    async with conn.cursor() as cur:
        await cur.execute(SCHEMA_SQL)
    await conn.commit()


async def upsert_candidate(conn, cand: "PaperCandidate", *, include_raw: bool = False) -> None:
    async with conn.cursor() as cur:
        await cur.execute(UPSERT_SQL, candidate_to_params(cand, include_raw=include_raw))


async def upsert_candidates(
    conn, cands: Iterable["PaperCandidate"], *, include_raw: bool = False
) -> int:
    count = 0
    async with conn.cursor() as cur:
        for cand in cands:
            await cur.execute(UPSERT_SQL, candidate_to_params(cand, include_raw=include_raw))
            count += 1
    return count


async def upsert_run(conn, run: "MatchRun") -> None:
    async with conn.cursor() as cur:
        await cur.execute(RUN_INSERT_SQL, run_to_params(run))
    await conn.commit()


async def count_candidates(conn) -> int:
    async with conn.cursor() as cur:
        await cur.execute("SELECT count(*) FROM paper_candidates")
        row = await cur.fetchone()
        return int(row[0]) if row else 0


async def count_by_source(conn) -> list[tuple[str, int]]:
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT source, count(*) FROM paper_candidates GROUP BY source ORDER BY source"
        )
        rows = await cur.fetchall()
        return [(r[0], int(r[1])) for r in rows]
