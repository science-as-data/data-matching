#!/usr/bin/env python3
"""Rebuild <schema>.openalex_arxiv_locations and <schema>.arxiv_openalex_pairs (openalex database).

Requires a complete stage run (scripts/stage_arxiv.py). Everything is replaced in one
transaction. Routes:
  location     a location in an OpenAlex arXiv source whose landing or PDF URL names the ID
  arxiv_doi    works.doi = https://doi.org/10.48550/arxiv.<id> (or 10.48550/<id>)
  journal_doi  works.doi = a DOI listed in the arXiv record
DOI lookups use the works.doi index via forced nested loops: a hash join would read all of
openalex.works.
"""
import argparse
import sys

import psycopg
from psycopg import sql

from common import dsn, fail_run, finish_run, ident, lock, log, start_run

# Both are "arXiv" repositories in the 2026-03-30 release; S4393918464 holds about 10% of
# arXiv locations. Other sources with arXiv URLs (EPTCS, Zenodo, ...) are rare and are not
# identity evidence of the same kind, so they are not scanned.
ARXIV_SOURCES = ["https://openalex.org/S4306400194", "https://openalex.org/S4393918464"]

STEPS = [
    ("locations", """
        INSERT INTO {m}.openalex_arxiv_locations (work_id, location_position, source_id, url_field, url, arxiv_id)
        SELECT l.work_id, l.location_position, l.source_id, f.field, f.url, {m}.arxiv_id_from_url(f.url)
        FROM {oa}.works_locations l
        CROSS JOIN LATERAL (VALUES ('landing', l.landing_page_url), ('pdf', l.pdf_url)) AS f(field, url)
        WHERE l.source_id = ANY(%(sources)s) AND f.url IS NOT NULL AND btrim(f.url) <> ''"""),
    ("analyze_locations", "ANALYZE {m}.openalex_arxiv_locations"),
    ("evidence_location", """
        CREATE TEMP TABLE ev ON COMMIT DROP AS
        SELECT DISTINCT a.arxiv_id, l.work_id, 'location'::text AS route, l.source_id AS detail
        FROM {m}.openalex_arxiv_locations l JOIN {m}.arxiv_papers a ON a.arxiv_id = l.arxiv_id"""),
    ("no_hashjoin", "SET LOCAL enable_hashjoin = off"),
    ("no_mergejoin", "SET LOCAL enable_mergejoin = off"),
    ("evidence_arxiv_doi", """
        INSERT INTO ev
        SELECT c.arxiv_id, w.id, 'arxiv_doi', w.doi
        FROM (SELECT arxiv_id, 'https://doi.org/10.48550/arxiv.' || arxiv_id AS doi FROM {m}.arxiv_papers
              UNION ALL
              SELECT arxiv_id, 'https://doi.org/10.48550/' || arxiv_id FROM {m}.arxiv_papers) c
        JOIN {oa}.works w ON w.doi = c.doi"""),
    ("evidence_journal_doi", """
        INSERT INTO ev
        SELECT d.arxiv_id, w.id, 'journal_doi', d.doi
        FROM (SELECT arxiv_id, doi, 'https://doi.org/' || doi AS url FROM {m}.arxiv_paper_dois) d
        JOIN {oa}.works w ON w.doi = d.url"""),
    ("pairs", """
        INSERT INTO {m}.arxiv_openalex_pairs
        SELECT g.arxiv_id, g.work_id, g.via_location, g.via_arxiv_doi, g.via_journal_doi,
               g.location_sources, g.journal_dois,
               w.type, w.doi, w.publication_year, w.referenced_works_count, w.cited_by_count,
               count(*) OVER (PARTITION BY g.arxiv_id), count(*) OVER (PARTITION BY g.work_id),
               %(run_id)s
        FROM (SELECT arxiv_id, work_id,
                     bool_or(route = 'location') AS via_location,
                     bool_or(route = 'arxiv_doi') AS via_arxiv_doi,
                     bool_or(route = 'journal_doi') AS via_journal_doi,
                     array_agg(DISTINCT detail ORDER BY detail) FILTER (WHERE route = 'location') AS location_sources,
                     array_agg(DISTINCT detail ORDER BY detail) FILTER (WHERE route = 'journal_doi') AS journal_dois
              FROM ev GROUP BY arxiv_id, work_id) g
        LEFT JOIN {oa}.works w ON w.id = g.work_id"""),
    ("reset_hashjoin", "SET LOCAL enable_hashjoin = on"),
    ("reset_mergejoin", "SET LOCAL enable_mergejoin = on"),
    ("analyze_pairs", "ANALYZE {m}.arxiv_openalex_pairs"),
]

COUNTS = """
    SELECT (SELECT count(*) FROM {m}.openalex_arxiv_locations) AS location_urls,
           (SELECT count(*) FROM {m}.openalex_arxiv_locations WHERE arxiv_id IS NULL) AS location_urls_unparsed,
           (SELECT count(*) FROM {m}.arxiv_openalex_pairs) AS pairs,
           (SELECT count(DISTINCT arxiv_id) FROM {m}.arxiv_openalex_pairs) AS arxiv_matched,
           (SELECT count(*) FROM {m}.arxiv_papers) AS arxiv_staged,
           (SELECT count(DISTINCT work_id) FROM {m}.arxiv_openalex_pairs) AS works_matched,
           (SELECT count(*) FROM {m}.arxiv_openalex_pairs WHERE via_location) AS pairs_via_location,
           (SELECT count(*) FROM {m}.arxiv_openalex_pairs WHERE via_arxiv_doi) AS pairs_via_arxiv_doi,
           (SELECT count(*) FROM {m}.arxiv_openalex_pairs WHERE via_journal_doi) AS pairs_via_journal_doi,
           (SELECT count(*) FROM {m}.arxiv_openalex_pairs WHERE work_type IS NULL) AS pairs_work_missing"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schema", default="matching")
    p.add_argument("--openalex-schema", default="openalex")
    p.add_argument("--openalex-release", required=True, help="snapshot release loaded, e.g. 2026-03-30")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    m, oa = ident(a.schema), ident(a.openalex_schema)
    oa_dsn = dsn("OPENALEX_DATABASE_URL")

    with psycopg.connect(oa_dsn) as conn:
        stage = conn.execute(sql.SQL(
            "SELECT run_id, counts FROM {m}.arxiv_openalex_runs WHERE step = 'stage' AND status = 'complete' "
            "ORDER BY run_id DESC LIMIT 1").format(m=m)).fetchone()
        if not stage:
            raise SystemExit("no complete stage run; run scripts/stage_arxiv.py --execute first")
        staged = conn.execute(sql.SQL("SELECT count(*), min(stage_run_id), max(stage_run_id) FROM {m}.arxiv_papers")
                              .format(m=m)).fetchone()
        if staged[0] != stage[1]["arxiv_papers"] or staged[1] != stage[0] or staged[2] != stage[0]:
            raise SystemExit(f"arxiv_papers does not match stage run {stage[0]}: {staged}")
        conn.rollback()
        params = {"openalex_release": a.openalex_release, "openalex_schema": a.openalex_schema,
                  "arxiv_sources": ARXIV_SOURCES, "stage_run_id": stage[0]}
        log(f"build parameters: {params}")
        if not a.execute:
            log("preview only; add --execute to build")
            return 0

        run_id = start_run(conn, a.schema, "build", params)
        try:
            with conn.transaction():
                lock(conn, a.schema)
                conn.execute(sql.SQL("TRUNCATE {m}.arxiv_openalex_pairs, {m}.openalex_arxiv_locations").format(m=m))
                counts = {}
                for name, stmt in STEPS:
                    log(f"step {name}")
                    params_ = {"sources": ARXIV_SOURCES, "run_id": run_id} if "%(" in stmt else None
                    cur = conn.execute(sql.SQL(stmt).format(m=m, oa=oa), params_)
                    if cur.rowcount >= 0 and name.startswith(("locations", "evidence", "pairs")):
                        counts[f"rows_{name}"] = cur.rowcount
                        log(f"  {cur.rowcount} rows")
                cur = conn.execute(sql.SQL(COUNTS).format(m=m))
                counts.update(zip([c.name for c in cur.description], cur.fetchone()))
                finish_run(conn, a.schema, run_id, counts)
        except BaseException as e:
            fail_run(oa_dsn, a.schema, run_id, e)
            raise
    log(f"build run {run_id} complete: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
