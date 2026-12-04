"""Migration, URL parsing, stage -> build -> verify in a disposable PostgreSQL cluster.

The server listens only on a Unix socket in a private temporary directory; no external DSN is
read, so production databases are never touched. Run: python tests/test_pipeline.py
"""
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import psycopg

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_pairs  # noqa: E402
import stage_arxiv  # noqa: E402
import verify  # noqa: E402

A, B, OTHER = "https://openalex.org/S4306400194", "https://openalex.org/S4393918464", "https://openalex.org/S1"

ARXIV_FIXTURE = """
CREATE SCHEMA arxiv_oai;
CREATE TABLE arxiv_oai.current_records (arxiv_id text PRIMARY KEY);
CREATE TABLE arxiv_oai.windows (from_date date, until_date date, loaded_at timestamptz);
CREATE TABLE arxiv_oai.current_papers (arxiv_id text, record_id bigint, datestamp date, deleted boolean,
    first_submitted_at timestamptz, version_count bigint, categories text, doi text);
INSERT INTO arxiv_oai.windows VALUES ('2005-09-16', '2026-11-24', now());
INSERT INTO arxiv_oai.current_papers VALUES
 ('2203.08213', 1, '2022-03-20', false, '2022-03-15', 2, 'cs.LG stat.ML',
  '10.1103/PhysRevB.72.014533, 10.1103/PhysRevB.74.029901.'),
 ('hep-th/9901001', 2, '2008-01-01', false, '1999-01-01', 1, 'hep-th', NULL),
 ('math/0101001', 3, '2008-01-01', false, '2001-01-01', 1, 'math.AG', '10.48550/arXiv.math/0101001'),
 ('2401.00001', 4, '2024-01-02', false, '2024-01-01', 1, 'cs.AI', ''),
 ('1803.03445', 5, '2018-03-10', false, '2018-03-09', 1, 'cs.CL', NULL);
INSERT INTO arxiv_oai.current_records SELECT arxiv_id FROM arxiv_oai.current_papers;
"""

OPENALEX_FIXTURE = f"""
CREATE SCHEMA openalex; CREATE SCHEMA matching;
CREATE TABLE openalex.works (id text PRIMARY KEY, doi text, type text, publication_year int,
    referenced_works_count int, cited_by_count bigint);
CREATE INDEX ON openalex.works (doi);
CREATE TABLE openalex.works_locations (work_id text, location_position int, source_id text,
    landing_page_url text, pdf_url text);
INSERT INTO openalex.works VALUES
 ('W1', NULL, 'preprint', 2022, 10, 3),
 ('W2', 'https://doi.org/10.48550/arxiv.2203.08213', 'preprint', 2022, 0, 0),
 ('W3', 'https://doi.org/10.1103/physrevb.72.014533', 'article', 2023, 40, 30),
 ('W4', NULL, 'preprint', 2001, 5, 1),
 ('W5', NULL, 'article', 2024, 1, 1),
 ('W6', NULL, 'preprint', 2018, 2, 2);
INSERT INTO openalex.works_locations VALUES
 ('W1', 0, '{A}', 'http://arxiv.org/abs/2203.08213v2', 'https://arxiv.org/pdf/2203.08213v2'),
 ('W3', 1, '{A}', 'https://doi.org/10.48550/arxiv.2203.08213', NULL),
 ('W4', 0, '{B}', '', 'https://arxiv.org/pdf/hep-th/9901001v1.pdf'),
 ('W4', 1, '{A}', 'http://export.arxiv.org/abs/math.AG/0101001', NULL),
 ('W5', 0, '{OTHER}', 'http://arxiv.org/abs/2401.00001', NULL),
 ('W5', 1, '{A}', 'https://ui.adsabs.harvard.edu/abs/2024arXiv240100001X/abstract', NULL),
 ('W6', 0, '{A}', 'http://dblp.uni-trier.de/db/journals/corr/corr1803.html#abs-1803-03445', NULL);
"""

URL_CASES = {
    "http://arxiv.org/abs/2203.08213": "2203.08213",
    "https://arxiv.org/pdf/2203.08213v12": "2203.08213",
    "https://arxiv.org/pdf/0704.0001.pdf": "0704.0001",
    "https://www.arxiv.org/abs/1504.04460": "1504.04460",
    "http://export.arxiv.org/pdf/1507.05707v1": "1507.05707",
    "https://128.84.21.199/abs/astro-ph/0009391": "astro-ph/0009391",
    "https://arxiv.org/abs/arXiv:2101.00001v1": "2101.00001",
    "https://arxiv.org/abs/2101.00001?context=cs": "2101.00001",
    "http://arxiv.org/abs/math.AG/0101001v3": "math/0101001",
    "https://arxiv.org/pdf/cond-mat/0207473.pdf": "cond-mat/0207473",
    "https://doi.org/10.48550/arxiv.2203.08213": "2203.08213",
    "https://doi.org/10.48550/ARXIV.ADAP-ORG/9611001": "adap-org/9611001",
    "https://doi.org/10.48550/2206.06216": "2206.06216",
    "http://dblp.uni-trier.de/db/journals/corr/corr1803.html#abs-1803-03445": "1803.03445",
    "https://dblp.org/db/journals/corr/corr0101.html#abs-cs-0101001": "cs/0101001",
    "https://ui.adsabs.harvard.edu/abs/2019arxiv190310424s/abstract": None,
    "http://cds.cern.ch/record/354306/files/9805016.pdf": None,
    "https://arxiv.org/abs/2203.082": None,
    "https://arxiv.org/list/cs.AI/recent": None,
    "https://notarxiv.org/abs/2203.08213": None,
}


def pg_bin():
    if os.getenv("PG_BIN"):
        return Path(os.environ["PG_BIN"])
    found = sorted(Path("/usr/lib/postgresql").glob("*/bin/initdb"), key=lambda p: int(p.parts[-3]))
    if not found:
        raise unittest.SkipTest("no PostgreSQL server binaries; set PG_BIN")
    return found[-1].parent


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b = pg_bin()
        cls.tmp = Path(tempfile.mkdtemp(prefix="axoa-pg-", dir="/tmp"))  # short socket path
        cls.data = cls.tmp / "pgdata"
        subprocess.run([b / "initdb", "-D", cls.data, "-A", "trust", "--no-locale", "-E", "UTF8"],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([b / "pg_ctl", "-D", cls.data, "-l", cls.data / "log", "-o",
                        f"-k {cls.tmp} -c listen_addresses=''", "-w", "start"], check=True, stdout=subprocess.DEVNULL)
        with psycopg.connect(f"host={cls.tmp} dbname=postgres", autocommit=True) as c:
            c.execute("CREATE DATABASE arxiv")
            c.execute("CREATE DATABASE openalex")
        cls.arxiv, cls.oa = f"host={cls.tmp} dbname=arxiv", f"host={cls.tmp} dbname=openalex"
        with psycopg.connect(cls.arxiv, autocommit=True) as c:
            c.execute(ARXIV_FIXTURE)
        with psycopg.connect(cls.oa, autocommit=True) as c:
            c.execute(OPENALEX_FIXTURE)
            c.execute((ROOT / "sql" / "001_schema.sql").read_text())
        cls.env = {k: os.environ.get(k) for k in ("ARXIV_DATABASE_URL", "OPENALEX_DATABASE_URL")}
        os.environ.update(ARXIV_DATABASE_URL=cls.arxiv, OPENALEX_DATABASE_URL=cls.oa)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        subprocess.run([pg_bin() / "pg_ctl", "-D", cls.data, "-m", "fast", "-w", "stop"],
                       check=False, stdout=subprocess.DEVNULL)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def quiet(self, fn, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = fn(*args)
        return code, out.getvalue()

    def pairs(self):
        with psycopg.connect(self.oa) as c:
            return {(r[0], r[1]): r[2:] for r in c.execute(
                "SELECT arxiv_id, work_id, via_location, via_arxiv_doi, via_journal_doi, works_per_arxiv, "
                "arxiv_per_work FROM matching.arxiv_openalex_pairs")}

    def test_url_parsing(self):
        with psycopg.connect(self.oa) as c:
            for url, expected in URL_CASES.items():
                with self.subTest(url=url):
                    got = c.execute("SELECT matching.arxiv_id_from_url(%s)", (url,)).fetchone()[0]
                    self.assertEqual(got, expected)

    def test_pipeline(self):
        self.assertEqual(self.quiet(stage_arxiv.main, [])[0], 0)  # preview writes nothing
        with psycopg.connect(self.oa) as c:
            self.assertEqual(c.execute("SELECT count(*) FROM matching.arxiv_openalex_runs").fetchone()[0], 0)
        for _ in range(2):  # a rerun replaces, not appends
            self.assertEqual(self.quiet(stage_arxiv.main, ["--execute"])[0], 0)
            self.assertEqual(self.quiet(build_pairs.main, ["--openalex-release", "2026-03-30", "--execute"])[0], 0)
            code, out = self.quiet(verify.main, ["--sample", "50"])
            self.assertEqual(code, 0, out)
            self.assertEqual(self.pairs(), {
                ("2203.08213", "W1"): (True, False, False, 3, 1),
                ("2203.08213", "W2"): (False, True, False, 3, 1),
                ("2203.08213", "W3"): (True, False, True, 3, 1),   # DataCite-DOI location + journal DOI
                ("hep-th/9901001", "W4"): (True, False, False, 1, 2),
                ("math/0101001", "W4"): (True, False, False, 1, 2),
                ("1803.03445", "W6"): (True, False, False, 1, 1),
            })  # 2401.00001 only appears under a source that is not scanned
        with psycopg.connect(self.oa) as c:
            dois = c.execute("SELECT arxiv_id, doi FROM matching.arxiv_paper_dois ORDER BY 2").fetchall()
            self.assertEqual(dois, [("2203.08213", "10.1103/physrevb.72.014533"),
                                    ("2203.08213", "10.1103/physrevb.74.029901")])
            runs = c.execute("SELECT step, status FROM matching.arxiv_openalex_runs ORDER BY run_id").fetchall()
            self.assertEqual(runs, [("stage", "complete"), ("build", "complete")] * 2)

    def test_verify_detects_tampering(self):
        self.quiet(stage_arxiv.main, ["--execute"])
        self.quiet(build_pairs.main, ["--openalex-release", "2026-03-30", "--execute"])
        with psycopg.connect(self.oa) as c:
            c.execute("UPDATE matching.arxiv_openalex_pairs SET works_per_arxiv = 9 WHERE work_id = 'W6'")
        try:
            code, out = self.quiet(verify.main, ["--sample", "50"])
            self.assertEqual(code, 1)
            self.assertIn('"multiplicity_columns_exact": false', out)
        finally:
            self.quiet(build_pairs.main, ["--openalex-release", "2026-03-30", "--execute"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
