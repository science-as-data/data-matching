#!/usr/bin/env python3
"""Copy arXiv articles from arxiv.arxiv_oai.current_papers into <schema>.arxiv_papers (openalex database).

Reads ARXIV_DATABASE_URL in a REPEATABLE READ, READ ONLY transaction and replaces the staged
rows of OPENALEX_DATABASE_URL in one transaction: the staging tables hold either the previous
copy or the new one, never a mix. Without --execute, only counts the source rows.
"""
import argparse
import sys

import psycopg
from psycopg import sql

from common import dsn, fail_run, finish_run, ident, lock, log, start_run

SELECT_LIST = ("arxiv_id, record_id, datestamp, deleted, first_submitted_at, version_count, "
               "split_part(categories, ' ', 1), doi")
COLUMNS = ["arxiv_id", "record_id", "datestamp", "deleted", "first_submitted_at", "version_count",
           "first_category", "doi_raw"]

# DOIs in the free-text doi field: tokens starting 10.<registrant>/, separated by whitespace or
# commas, trailing punctuation removed. Semicolons stay (they occur inside SICI DOIs).
DOIS = """INSERT INTO {m}.arxiv_paper_dois (arxiv_id, doi)
          SELECT DISTINCT arxiv_id, d
          FROM (SELECT arxiv_id, rtrim(lower(t[1]), '.;:') AS d
                FROM {m}.arxiv_papers, regexp_matches(doi_raw, '(10\\.[0-9]{{4,9}}/[^\\s,]+)', 'g') AS t) s
          WHERE d ~ '^10\\.[0-9]{{4,9}}/.' AND d NOT LIKE '10.48550/%'"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schema", default="matching")
    p.add_argument("--source-schema", default="arxiv_oai")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    m, src = ident(a.schema), ident(a.source_schema)
    arxiv_dsn, oa_dsn = dsn("ARXIV_DATABASE_URL"), dsn("OPENALEX_DATABASE_URL")

    with psycopg.connect(arxiv_dsn) as sconn:
        sconn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        n_source = sconn.execute(sql.SQL("SELECT count(*) FROM {}.current_records").format(src)).fetchone()[0]
        windows = sconn.execute(sql.SQL(
            "SELECT count(*), min(from_date)::text, max(until_date)::text, max(loaded_at)::text "
            "FROM {}.windows").format(src)).fetchone()
        params = {"source": f"arxiv.{a.source_schema}.current_papers", "source_rows": n_source,
                  "windows": windows[0], "windows_from": windows[1], "windows_until": windows[2],
                  "windows_last_loaded_at": windows[3]}
        log(f"source: {params}")
        if not a.execute:
            log("preview only; add --execute to stage")
            return 0

        with psycopg.connect(oa_dsn) as oconn:
            run_id = start_run(oconn, a.schema, "stage", params)
            try:
                with oconn.transaction():
                    lock(oconn, a.schema)
                    oconn.execute(sql.SQL("TRUNCATE {m}.arxiv_openalex_pairs, {m}.arxiv_paper_dois, "
                                          "{m}.arxiv_papers").format(m=m))
                    copy_out = sql.SQL("COPY (SELECT {}, {}::bigint FROM {}.current_papers) TO STDOUT").format(
                        sql.SQL(SELECT_LIST), sql.Literal(run_id), src)
                    copy_in = sql.SQL("COPY {m}.arxiv_papers ({cols}, stage_run_id) FROM STDIN").format(
                        m=m, cols=sql.SQL(", ").join(map(sql.Identifier, COLUMNS)))
                    with sconn.cursor().copy(copy_out) as out, oconn.cursor().copy(copy_in) as inp:
                        for chunk in out:
                            inp.write(chunk)
                    n = oconn.execute(sql.SQL("SELECT count(*) FROM {m}.arxiv_papers").format(m=m)).fetchone()[0]
                    log(f"staged {n} articles")
                    if n != n_source:
                        raise RuntimeError(f"staged {n} rows but the source reports {n_source}")
                    n_dois = oconn.execute(sql.SQL(DOIS).format(m=m)).rowcount
                    log(f"parsed {n_dois} (article, DOI) rows")
                    oconn.execute(sql.SQL("ANALYZE {m}.arxiv_papers").format(m=m))
                    oconn.execute(sql.SQL("ANALYZE {m}.arxiv_paper_dois").format(m=m))
                    finish_run(oconn, a.schema, run_id, {"arxiv_papers": n, "arxiv_paper_dois": n_dois})
            except BaseException as e:
                fail_run(oa_dsn, a.schema, run_id, e)
                raise
    log(f"stage run {run_id} complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
