-- Migration 001: arXiv <-> OpenAlex paper-identity pairs, schema `matching` of the
-- `openalex` database. Once applied, do not edit; change through a new numbered file.
-- Written by scripts/stage_arxiv.py and scripts/build_pairs.py; checked by scripts/verify.py.
-- Nothing here alters the openalex schema or the arxiv database.
BEGIN;

-- One row per script execution. Rows are committed before the work they describe,
-- so a failed or interrupted run remains visible with status 'running' or 'failed'.
CREATE TABLE matching.arxiv_openalex_runs (
    run_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    step text NOT NULL CHECK (step IN ('stage', 'build')),
    status text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'complete', 'failed')),
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    parameters jsonb NOT NULL DEFAULT '{}',
    counts jsonb NOT NULL DEFAULT '{}',
    error text
);

-- Copy of arxiv.arxiv_oai.current_papers (one row per article, current OAI state).
CREATE TABLE matching.arxiv_papers (
    arxiv_id text PRIMARY KEY CHECK (arxiv_id ~ '^([a-z-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})$'),
    record_id bigint NOT NULL,
    datestamp date NOT NULL,
    deleted boolean NOT NULL,
    first_submitted_at timestamptz,
    version_count integer,
    first_category text,
    doi_raw text,
    stage_run_id bigint NOT NULL REFERENCES matching.arxiv_openalex_runs(run_id)
);

-- DOIs listed in an arXiv record's doi field, lower-cased; 10.48550 (arXiv's own) excluded.
CREATE TABLE matching.arxiv_paper_dois (
    arxiv_id text NOT NULL REFERENCES matching.arxiv_papers(arxiv_id),
    doi text NOT NULL CHECK (doi ~ '^10\.[0-9]{4,9}/' AND doi = lower(doi)),
    PRIMARY KEY (arxiv_id, doi)
);
CREATE INDEX arxiv_paper_dois_doi_idx ON matching.arxiv_paper_dois(doi);

-- Every non-empty landing or PDF URL of a location in an OpenAlex arXiv source, with the
-- arXiv identifier parsed from it (NULL when the URL is not a recognised arXiv form).
CREATE TABLE matching.openalex_arxiv_locations (
    work_id text NOT NULL,
    location_position integer,
    source_id text NOT NULL,
    url_field text NOT NULL CHECK (url_field IN ('landing', 'pdf')),
    url text NOT NULL,
    arxiv_id text
);
CREATE INDEX openalex_arxiv_locations_arxiv_id_idx ON matching.openalex_arxiv_locations(arxiv_id);
CREATE INDEX openalex_arxiv_locations_work_id_idx ON matching.openalex_arxiv_locations(work_id);

-- One row per (arXiv article, OpenAlex work) supported by at least one route. Many-to-many:
-- OpenAlex often holds a preprint and a published version as separate works, and a work can
-- carry several arXiv identifiers. The route flags are the evidence; no pair is preferred.
CREATE TABLE matching.arxiv_openalex_pairs (
    arxiv_id text NOT NULL REFERENCES matching.arxiv_papers(arxiv_id),
    work_id text NOT NULL,
    via_location boolean NOT NULL,     -- arXiv-source location URL names this arXiv ID
    via_arxiv_doi boolean NOT NULL,    -- works.doi is 10.48550/arxiv.<id> (or 10.48550/<id>)
    via_journal_doi boolean NOT NULL,  -- works.doi is a DOI listed in the arXiv record
    location_sources text[],
    journal_dois text[],
    work_type text,
    work_doi text,
    publication_year integer,
    referenced_works_count integer,
    cited_by_count bigint,
    works_per_arxiv integer NOT NULL,
    arxiv_per_work integer NOT NULL,
    build_run_id bigint NOT NULL REFERENCES matching.arxiv_openalex_runs(run_id),
    PRIMARY KEY (arxiv_id, work_id),
    CHECK (via_location OR via_arxiv_doi OR via_journal_doi)
);
CREATE INDEX arxiv_openalex_pairs_work_id_idx ON matching.arxiv_openalex_pairs(work_id);

-- One row per staged arXiv article, matched or not.
CREATE VIEW matching.arxiv_openalex_coverage AS
SELECT a.arxiv_id, a.first_submitted_at, a.first_category, a.deleted,
       count(p.work_id) AS n_works,
       coalesce(bool_or(p.via_location), false) AS via_location,
       coalesce(bool_or(p.via_arxiv_doi), false) AS via_arxiv_doi,
       coalesce(bool_or(p.via_journal_doi), false) AS via_journal_doi,
       array_agg(p.work_id ORDER BY p.work_id) FILTER (WHERE p.work_id IS NOT NULL) AS work_ids
FROM matching.arxiv_papers a
LEFT JOIN matching.arxiv_openalex_pairs p USING (arxiv_id)
GROUP BY a.arxiv_id;

-- Normalise an arXiv identifier: lower case, no "arxiv:" prefix, no version suffix, and no
-- subject class in old-style identifiers ("math.AG/0101001" -> "math/0101001").
CREATE FUNCTION matching.arxiv_id_normalize(id text) RETURNS text
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT CASE WHEN x ~ '^([a-z-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})$' THEN x END
    FROM (SELECT regexp_replace(regexp_replace(regexp_replace(lower(btrim(id)),
            '^arxiv:', ''), 'v[0-9]+$', ''), '^([a-z-]+)\.[a-z-]+/([0-9]{7})$', '\1/\2') AS x) s
$$;

-- The arXiv identifier named by a URL, or NULL. Recognised forms:
--   http(s)://[www.|export.]arxiv.org/(abs|pdf)/[arXiv:]<id>[vN][.pdf][/][?...|#...]
--   (also the legacy host 128.84.21.199)
--   http(s)://[dx.]doi.org/10.48550/[arxiv.]<id>[vN]
--   dblp CoRR pages: .../corrYYMM.html#abs-YYMM-NNNNN or #abs-<archive>-NNNNNNN
CREATE FUNCTION matching.arxiv_id_from_url(url text) RETURNS text
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT matching.arxiv_id_normalize(coalesce(
        substring(u FROM '^https?://(?:www\.|export\.)?(?:arxiv\.org|128\.84\.21\.199)/(?:abs|pdf)/((?:arxiv:)?(?:[a-z-]+(?:\.[a-z-]+)?/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?)(?:\.pdf)?/?(?:[?#].*)?$'),
        substring(u FROM '^https?://(?:dx\.)?doi\.org/10\.48550/(?:arxiv\.)?((?:[a-z-]+(?:\.[a-z-]+)?/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?)$'),
        regexp_replace(substring(u FROM '/corr[0-9]{4}\.html#abs-([0-9]{4}-[0-9]{4,5})$'), '-', '.'),
        regexp_replace(substring(u FROM '/corr[0-9]{4}\.html#abs-([a-z-]+-[0-9]{7})$'), '-([0-9]{7})$', '/\1')))
    FROM (SELECT lower(btrim(url)) AS u) s
$$;

COMMIT;
