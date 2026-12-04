# arXiv ↔ OpenAlex: paper identity

Pairs every arXiv article in the OAI-PMH harvest (`arxiv.arxiv_oai.current_papers`) with
the OpenAlex works that represent it, in schema `matching` of the `openalex` database. The
unit is a (arXiv article, OpenAlex work) pair. Pairs are many-to-many and none is marked
preferred: OpenAlex often holds a preprint and its published version as separate works, and
one work can carry several arXiv identifiers.

Python 3.10+ with `psycopg` 3. Scripts import `common.py` from their own directory, so
invoke them as files.

## Running

```bash
bash scripts/tmux.sh                 # migration if absent, stage, build, verify, in tmux
tmux attach -t arxiv-openalex        # watch; detach with Ctrl-b d
```

`scripts/tmux.sh` starts `scripts/run.sh` in a detached session named `arxiv-openalex`
(override with `SESSION=`), logs to `logs/<UTC stamp>.log`, and keeps the pane open after
the pipeline ends, printing its exit status. It refuses to start if the session exists.
`run.sh` stops at the first failing step. Defaults, all overridable by environment:

| Variable | Default |
|---|---|
| `ARXIV_DATABASE_URL` | `host=localhost dbname=arxiv user=simone` |
| `OPENALEX_DATABASE_URL` | `host=localhost dbname=openalex user=simone` |
| `OPENALEX_RELEASE` | `2026-03-30`, the snapshot loaded into `openalex` (recorded, not detected) |

The steps can also be run on their own; each previews without `--execute`:

```bash
export ARXIV_DATABASE_URL='host=localhost dbname=arxiv user=simone'
export OPENALEX_DATABASE_URL='host=localhost dbname=openalex user=simone'
psql "$OPENALEX_DATABASE_URL" -X -v ON_ERROR_STOP=1 -f sql/001_schema.sql   # once
python scripts/stage_arxiv.py --execute
python scripts/build_pairs.py --openalex-release 2026-03-30 --execute
python scripts/verify.py --output reports/<stamp>-verification.json
python tests/test_pipeline.py        # disposable cluster; reads no DSN
```

`stage_arxiv.py` copies the current arXiv state into `matching.arxiv_papers` and parses
DOIs into `matching.arxiv_paper_dois`. `build_pairs.py` rebuilds
`matching.openalex_arxiv_locations` and `matching.arxiv_openalex_pairs`. Each writes in
one transaction, under an advisory lock, and records a row in
`matching.arxiv_openalex_runs`; that row is committed first, so an interrupted run
shows as `running` and a failed one as `failed`, with the previous tables intact. Staging
empties the pairs (they reference the staged articles), so rerun the build after a stage.
`verify.py` is read-only and exits 1 if a check fails.

## Routes

A pair exists when at least one route links them; its flags record which ones did.

| Flag | Evidence |
|---|---|
| `via_location` | A location in an OpenAlex arXiv source whose landing or PDF URL names the arXiv ID |
| `via_arxiv_doi` | `works.doi` is the arXiv DataCite DOI, `10.48550/arxiv.<id>` (or `10.48550/<id>`) |
| `via_journal_doi` | `works.doi` is a DOI listed in the arXiv record's `doi` field |

Two sources are scanned: `S4306400194` ("arXiv (Cornell University)") and `S4393918464`
("ArXiv.org", about 10% of arXiv locations in the 2026-03-30 release). arXiv URLs under
other sources (EPTCS, Zenodo, institutional repositories) are rare and are not scanned.

`matching.arxiv_id_from_url` recognises `arxiv.org` (also `www.`, `export.`, and the legacy
`128.84.21.199`) `abs` and `pdf` URLs, with or without `arXiv:`, a version, `.pdf`, or a
query; `doi.org/10.48550/...` URLs; and dblp CoRR anchors (`#abs-1803-03445`). IDs are
lower-cased, versions removed, and old-style subject classes dropped
(`math.AG/0101001` → `math/0101001`). Other URLs in the arXiv sources, such as ADS
abstract pages, give NULL and are kept in `openalex_arxiv_locations` for inspection.
Parsed IDs that do not exist in the harvest simply join nothing.

The arXiv `doi` field is free text and stays unchanged in `arxiv_papers.doi_raw`. Tokens
starting `10.<registrant>/`, split on whitespace and commas, with trailing `.;:` removed and
lower-cased, go to `arxiv_paper_dois`. OpenAlex DOIs are lower-case (none of a 150,256-DOI
sample was not), so the comparison is exact. A listed DOI can name an erratum or a related
paper, not only the published version; such pairs show only `via_journal_doi`, and
`work_type` helps to tell.

## Tables

| Table or view | Contents |
|---|---|
| `arxiv_openalex_runs` | One row per stage or build: status, parameters, counts, error |
| `arxiv_papers` | Copy of `current_papers`: ID, dates, version count, first listed category, raw DOI field |
| `arxiv_paper_dois` | (arXiv ID, DOI) parsed from the raw field, arXiv's own `10.48550` excluded |
| `openalex_arxiv_locations` | Each landing or PDF URL of an arXiv-source location, with the parsed ID or NULL |
| `arxiv_openalex_pairs` | Pairs, route flags, location sources, matched DOIs, work type, DOI, year, reference and citation counts, `works_per_arxiv`, `arxiv_per_work` |
| `arxiv_openalex_coverage` (view) | One row per staged article, matched or not, with its routes and work IDs |

`first_category` is the first token of the categories field; as in the arXiv pipelines, its
position is not taken to establish a primary category.

To collect references or citations, use every work paired with an article: a preprint
record created from the arXiv DOI often has no references while the published version has
them. For example, `0709.3609` pairs with a journal article holding 39 references and 34
citations, and with a preprint record holding none.

## Verification

`verify.py` checks that the staged IDs equal `current_records` (count and MD5 over the
sorted IDs); that the latest stage and build are complete and every row carries their run
IDs; that every paired work exists in `openalex.works`; and that `works_per_arxiv` and
`arxiv_per_work` are exact. For a seeded random sample of pairs (default 2,000) it
re-derives each claimed route from `openalex.works_locations`, `works.doi`, and the parsed
DOIs; for an equal sample of unmatched articles it confirms no work has their arXiv DOI.
These checks confirm that the pairs follow from the evidence; they do not measure whether
OpenAlex's own records are correct, nor recall beyond the three routes.

Reports are written to `reports/`; logs go to `logs/`, which Git ignores.

## Caveats

- OpenAlex is the 2026-03-30 snapshot and the harvest runs to 2026-11-24, so articles
  submitted after the snapshot cannot match. Reports give coverage by first-submission
  year and for articles submitted before the release date.
- A 1,000-article pilot (submitted before 2026-03-01) matched 996. The four misses, all
  August 2025, are in the live API under their journal versions, which gained the arXiv
  link after the snapshot and whose arXiv records list no DOI.
- No title or author matching is attempted; unmatched articles are left unmatched.
