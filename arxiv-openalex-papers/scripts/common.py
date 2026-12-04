"""Shared helpers: connections, schema names, and run bookkeeping."""
import json
import os
import re

import psycopg
from psycopg import sql

NAME = re.compile(r"^[a-z_][a-z0-9_]*$")


def dsn(var):
    value = os.environ.get(var)
    if not value:
        raise SystemExit(f"set {var} (e.g. 'host=localhost dbname=... user=...')")
    return value


def ident(name):
    if not NAME.match(name):
        raise SystemExit(f"invalid schema name: {name!r}")
    return sql.Identifier(name)


def start_run(conn, schema, step, parameters):
    """Insert and commit a 'running' row, so an interrupted run stays visible."""
    with conn.transaction():
        return conn.execute(sql.SQL("INSERT INTO {}.arxiv_openalex_runs (step, parameters) VALUES (%s, %s) "
                                    "RETURNING run_id").format(ident(schema)),
                            (step, json.dumps(parameters))).fetchone()[0]


def finish_run(conn, schema, run_id, counts):
    conn.execute(sql.SQL("UPDATE {}.arxiv_openalex_runs SET status = 'complete', finished_at = clock_timestamp(), "
                         "counts = %s WHERE run_id = %s").format(ident(schema)), (json.dumps(counts), run_id))


def fail_run(dsn_value, schema, run_id, error):
    with psycopg.connect(dsn_value) as conn:
        conn.execute(sql.SQL("UPDATE {}.arxiv_openalex_runs SET status = 'failed', finished_at = clock_timestamp(), "
                             "error = %s WHERE run_id = %s").format(ident(schema)), (str(error)[:4000], run_id))


def log(message):
    from datetime import datetime, timezone
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}", flush=True)


def lock(conn, schema):
    """Transaction-scoped advisory lock: one stage or build writes <schema> at a time; waits otherwise."""
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"{schema}.arxiv_openalex",))
