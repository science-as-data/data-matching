#!/usr/bin/env python3
"""Check the latest build of <schema>.arxiv_openalex_pairs and report coverage as JSON.

Read-only. Exits 1 if any check fails. Checks:
  * the staged articles equal arxiv.<source>.current_records, by count and by ID checksum;
  * the latest stage and build runs are complete and the tables carry their run IDs;
  * every pair's work exists in openalex.works, and works_per_arxiv / arxiv_per_work are exact;
  * for a random sample of pairs, each claimed route is re-derived from the source tables;
  * for a random sample of unmatched articles, no work has their arXiv DOI.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from common import dsn, ident, log

ID_CHECKSUM = "SELECT count(*), md5(string_agg(arxiv_id, ',' ORDER BY arxiv_id)) FROM {}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schema", default="matching")
    p.add_argument("--openalex-schema", default="openalex")
    p.add_argument("--source-schema", default="arxiv_oai")
    p.add_argument("--sample", type=int, default=2000)
    p.add_argument("--seed", type=float, default=0.20261128)
    p.add_argument("--output", help="write the JSON report here as well as to stdout")
    a = p.parse_args(argv)
    m, oa, src = ident(a.schema), ident(a.openalex_schema), ident(a.source_schema)
    checks, report = {}, {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    with psycopg.connect(dsn("ARXIV_DATABASE_URL")) as sconn:
        sconn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        source = sconn.execute(sql.SQL(ID_CHECKSUM).format(sql.SQL("{}.current_records").format(src))).fetchone()

    with psycopg.connect(dsn("OPENALEX_DATABASE_URL"), row_factory=dict_row) as conn:
        conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        q = lambda s, *args: conn.execute(sql.SQL(s).format(m=m, oa=oa), *args)
        staged = q(ID_CHECKSUM.format("{m}.arxiv_papers")).fetchone()
        checks["staged_equals_source"] = (staged["count"], staged["md5"]) == tuple(source)
        report["source_articles"] = source[0]

        runs = {r["step"]: r for r in q("SELECT DISTINCT ON (step) * FROM {m}.arxiv_openalex_runs "
                                        "ORDER BY step, run_id DESC").fetchall()}
        report["runs"] = {k: {x: (str(v[x]) if x.endswith("_at") else v[x])
                              for x in ("run_id", "status", "started_at", "finished_at", "parameters", "counts")}
                          for k, v in runs.items()}
        stage, build = runs.get("stage"), runs.get("build")
        checks["stage_complete"] = bool(stage) and stage["status"] == "complete"
        checks["build_complete"] = bool(build) and build["status"] == "complete"
        if not (checks["stage_complete"] and checks["build_complete"]):
            return finish(report, checks, a.output)
        checks["build_after_stage"] = build["parameters"]["stage_run_id"] == stage["run_id"]
        r = q("SELECT count(*) FILTER (WHERE stage_run_id <> %s) AS n FROM {m}.arxiv_papers",
              (stage["run_id"],)).fetchone()
        checks["papers_from_latest_stage"] = r["n"] == 0
        r = q("SELECT count(*) FILTER (WHERE build_run_id <> %s) AS other, count(*) AS n "
              "FROM {m}.arxiv_openalex_pairs", (build["run_id"],)).fetchone()
        checks["pairs_from_latest_build"] = r["other"] == 0 and r["n"] == build["counts"]["pairs"]

        r = q("""SELECT count(*) AS n FROM {m}.arxiv_openalex_pairs p
                 WHERE NOT EXISTS (SELECT 1 FROM {oa}.works w WHERE w.id = p.work_id)""").fetchone()
        checks["pair_works_exist"] = r["n"] == 0
        report["pairs_with_missing_work"] = r["n"]
        r = q("""SELECT count(*) AS n FROM (
                   SELECT works_per_arxiv, arxiv_per_work,
                          count(*) OVER (PARTITION BY arxiv_id) AS wa, count(*) OVER (PARTITION BY work_id) AS aw
                   FROM {m}.arxiv_openalex_pairs) s
                 WHERE works_per_arxiv <> wa OR arxiv_per_work <> aw""").fetchone()
        checks["multiplicity_columns_exact"] = r["n"] == 0

        # Re-derive each claimed route for a random sample of pairs, from the openalex tables.
        q("SELECT setseed(%s)", (a.seed,))
        sample = q("""SELECT * FROM (SELECT * FROM {m}.arxiv_openalex_pairs ORDER BY random()
                      LIMIT %s) s ORDER BY arxiv_id""", (a.sample,)).fetchall()
        bad = []
        for s in sample:
            if s["via_location"]:
                ok = q("""SELECT EXISTS (SELECT 1 FROM {oa}.works_locations l
                           WHERE l.work_id = %s AND l.source_id = ANY(%s)
                             AND %s IN ({m}.arxiv_id_from_url(l.landing_page_url),
                                        {m}.arxiv_id_from_url(l.pdf_url))) AS ok""",
                       (s["work_id"], s["location_sources"], s["arxiv_id"])).fetchone()["ok"]
                if not ok:
                    bad.append((s["arxiv_id"], s["work_id"], "location"))
            if s["via_arxiv_doi"] and s["work_doi"] not in (
                    f"https://doi.org/10.48550/arxiv.{s['arxiv_id']}", f"https://doi.org/10.48550/{s['arxiv_id']}"):
                bad.append((s["arxiv_id"], s["work_id"], "arxiv_doi"))
            if s["via_journal_doi"]:
                ok = q("""SELECT EXISTS (SELECT 1 FROM {m}.arxiv_paper_dois d
                           WHERE d.arxiv_id = %s AND 'https://doi.org/' || d.doi = %s) AS ok""",
                       (s["arxiv_id"], s["work_doi"])).fetchone()["ok"]
                if not ok:
                    bad.append((s["arxiv_id"], s["work_id"], "journal_doi"))
        checks["sampled_routes_rederived"] = not bad
        report["sampled_pairs"], report["sampled_route_failures"] = len(sample), bad[:50]

        # Unmatched articles: their arXiv DOI must not be any work's DOI (indexed lookup).
        unmatched = q("""SELECT arxiv_id FROM (SELECT a.arxiv_id FROM {m}.arxiv_papers a
                         WHERE NOT EXISTS (SELECT 1 FROM {m}.arxiv_openalex_pairs p WHERE p.arxiv_id = a.arxiv_id)
                         ORDER BY random() LIMIT %s) s""", (a.sample,)).fetchall()
        dois = [f"https://doi.org/10.48550/arxiv.{u['arxiv_id']}" for u in unmatched]
        hits = q("SELECT count(*) AS n FROM {oa}.works WHERE doi = ANY(%s)", (dois,)).fetchone()["n"]
        checks["sampled_unmatched_have_no_arxiv_doi_work"] = hits == 0
        report["sampled_unmatched"] = len(unmatched)

        release = build["parameters"]["openalex_release"]
        report["coverage"] = q("""
            SELECT count(*) AS articles, count(*) FILTER (WHERE n_works > 0) AS matched,
                   count(*) FILTER (WHERE via_location) AS via_location,
                   count(*) FILTER (WHERE via_arxiv_doi) AS via_arxiv_doi,
                   count(*) FILTER (WHERE via_journal_doi) AS via_journal_doi,
                   count(*) FILTER (WHERE n_works > 1) AS several_works,
                   count(*) FILTER (WHERE first_submitted_at < %(r)s::date) AS before_release,
                   count(*) FILTER (WHERE first_submitted_at < %(r)s::date AND n_works > 0) AS before_release_matched
            FROM {m}.arxiv_openalex_coverage""", {"r": release}).fetchone()
        report["coverage_by_first_submission_year"] = {
            r["y"]: [r["matched"], r["n"]] for r in q("""
                SELECT coalesce(extract(year FROM first_submitted_at)::int::text, 'unknown') AS y,
                       count(*) FILTER (WHERE n_works > 0) AS matched, count(*) AS n
                FROM {m}.arxiv_openalex_coverage GROUP BY 1 ORDER BY 1""").fetchall()}
        report["works_per_arxiv"] = {str(r["k"]): r["n"] for r in q(
            "SELECT least(n_works, 5) AS k, count(*) AS n FROM {m}.arxiv_openalex_coverage GROUP BY 1 ORDER BY 1")}
        report["arxiv_per_work"] = {str(r["k"]): r["n"] for r in q(
            """SELECT least(arxiv_per_work, 5) AS k, count(DISTINCT work_id) AS n
               FROM {m}.arxiv_openalex_pairs GROUP BY 1 ORDER BY 1""")}
        report["pair_work_types"] = {str(r["work_type"]): r["n"] for r in q(
            "SELECT work_type, count(*) AS n FROM {m}.arxiv_openalex_pairs GROUP BY 1 ORDER BY 2 DESC")}
    return finish(report, checks, a.output)


def finish(report, checks, output):
    report["checks"] = checks
    report["ok"] = all(checks.values())
    text = json.dumps(report, indent=1, default=str)
    print(text)
    if output:
        with open(output, "w") as f:
            f.write(text + "\n")
    log("verification " + ("passed" if report["ok"] else "FAILED: " + ", ".join(k for k, v in checks.items() if not v)))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
