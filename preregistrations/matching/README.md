# Pre-registration → paper matching

Link pre-registrations collected by the study-preregistrations platforms (`aspredicted/`,
`osf/`, `zenodo/`, `clinicaltrials/`, `aea-rct/`) to candidate working papers
or published papers, using six bibliographic / web sources:

- **OpenAlex** -- free REST API, polite pool via email
- **CORE.ac.uk** -- free REST v3 API, requires API key
- **Google Scholar** -- via `scholarly` (default, free, fragile) or SerpAPI
- **Scopus** -- via headless Selenium against the regular Scopus UI; requires
  a cookie jar exported from a logged-in institutional session
- **Google Web Search** -- via Google Custom Search JSON API (default) or
  SerpAPI. Best at finding the AsPredicted/OSF URL cited verbatim in a
  paper's methods or footnotes.
- **DuckDuckGo Web Search** -- via the `ddgs` package, no API key. Free
  but limited: DDG's index does not preserve URL paths, so it is a
  title-search source only (the orchestrator skips DDG for `prereg_url`).

For every pre-reg, each selected source is queried by any identifier the
pre-reg carries (DOI, NCT, AEARCTR, OSF GUID, AsPredicted URL) and by
title+author. Returned candidates are scored 0-1, low-score noise is
dropped, and a `cluster_key` is attached so consumers can roll cross-source
rows up to "distinct papers".

> **TL;DR -- empirical performance on 100 AsPredicted pre-regs**
> (full breakdown in [EXPERIMENTS.md](EXPERIMENTS.md))
>
> | Source | Best signal | Confirmed matches (best per pre-reg ≥ threshold) | Unique |
> |---|---|---|---|
> | OpenAlex title+author | broad recall on title overlap | 14 ≥ 0.7 | 8 |
> | Google web URL search | papers citing the pre-reg URL verbatim | 32 ≥ 0.9 | 26 |
> | DuckDuckGo title+author | grey-literature fallback | 2 ≥ 0.7 | 0 |
> | **Union** (≥0.7 OA, ≥0.9 Google, ≥0.7 DDG) | | **40 / 100** | -- |
>
> Google URL search is the highest-precision signal for AsPredicted; the
> two methods (URL citation + bibliographic title) are complementary, not
> overlapping.

> **Round 2 (2026-05-18) — full-corpus crawls + classifier pipeline**
> ([Round 2 section in EXPERIMENTS.md](EXPERIMENTS.md#round-2-2026-05-16--17--18--full-crawls-classifier-pipeline-serpapi-url-citation-labels))
>
> Scaled from the 100-prereg probes to full corpora and built a
> record-linkage classifier on the resulting labels.
>
> | | AEA RCT (of 11,746) | AsPredicted (of 25,436) |
> |---|---|---|
> | Crawled | 11,743 (99.97%) | 9,030 (partial; OpenAlex AsPredicted path produces 0 fulltext hits and was paused) |
> | **Distinct pre-regs with ≥1 positive label** | **924** (OpenAlex `fulltext.search:AEARCTR-XXXXXXX`, gold) | **1,756** (1,524 SerpAPI URL-citation + 248 weak title-overlap) |
>
> Key findings, briefly:
>
> - OpenAlex `filter=fulltext.search:` is a strong gold-label channel
>   for AEA RCT (AEARCTR IDs are unique tokens, body-indexed) but a dead
>   end for AsPredicted (URL paths are tokenised away by Google-like
>   analysers; no query form recovers them at scale).
> - **Concurrent fulltext.search requests get silently load-shed by
>   OpenAlex** (HTTP 200 + empty `results`, no 429) — sequential probes
>   work fine. Real gotcha; documented in EXPERIMENTS.md.
> - **SerpAPI `q="aspredicted.org/<slug>"` is the right tool for
>   AsPredicted**: 35% hit rate after filtering, ~90% precision, gives
>   us 1,524 strong URL-citation positives from a 4,500-call run.
> - Classifier pipeline (v1) is in `matching/training/` (build_labels →
>   extract_features → train_classifier → eval_report) plus
>   `matching/classifier.py` for offline re-ranking. v2 with the
>   SerpAPI labels is the next planned run.

## Setup

Run these commands from `data-matching/preregistrations/matching/`.
Crawler exports are external inputs; no sibling crawler checkout is required.
Historical experiment paths beginning with `matching/` or `EDA/` are relative
to `data-matching/preregistrations/`.


```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # fill CORE_API_KEY, OPENALEX_EMAIL, optionally SCOPUS_COOKIE_FILE
```

## CLI

```bash
# Single pre-reg (defaults: source=openalex,core,scholar; output=./data)
python main.py match clinicaltrials NCT04123456
python main.py match aspredicted 22dq47 --source openalex,core

# Batch from a study-preregistrations crawler's JSONL
python main.py match-batch --platform aea-rct \
    --input /path/to/study-preregistrations/aea-rct/data/trials.jsonl \
    --source openalex,core

# Batch from a study-preregistrations crawler's Postgres table
python main.py match-batch --platform aspredicted \
    --prereg-dsn postgresql:///aspredicted \
    --dsn postgresql:///matching

# Storage stats
python main.py stats
python main.py stats --dsn postgresql:///matching

# One-time schema setup for Postgres output
python main.py init-db --dsn postgresql:///matching
```

`--source` is a comma-separated list. Scopus is **not** in the default --
opt in explicitly: `--source openalex,core,scholar,scopus`.

`match-batch` writes a checkpoint to `{output}/match_checkpoint_{platform}.json`
and resumes by default; pass `--no-resume` to re-process everything.

## Architecture

```
                 ┌──────────────────┐
                 │  input_loaders   │  one branch per platform → MatchQuery
                 └────────┬─────────┘
                          │
                          ▼
   ┌──────────────────────────────────────────┐
   │           orchestrator.match_one         │
   │  fan-out:                                │
   │     ├─ search_by_identifier(...)         │  per (scheme, source)
   │     └─ search_by_title_author(...)       │  per source
   │  └─ asyncio.gather                       │
   └────────┬─────────────────────────────────┘
            │ raw PaperCandidate list
            ▼
   ┌──────────────────────────────────────────┐
   │  dedupe.score_all  →  drop_below(min)    │
   │  → within_source_collapse  → cluster     │
   └────────┬─────────────────────────────────┘
            │ scored + clustered candidates
            ▼
        JSONL  ──── and/or ────►  paper_candidates (Postgres)
```

- **No base class** for source adapters -- each is a flat module under
  [sources/](sources/) exposing the same informal interface:
  - `NAME: str` -- registry key
  - `SUPPORTS_FULLTEXT_ID_SEARCH: bool` -- can the source's regular
    identifier search find matches in body text (vs. just title/abstract)
  - `SUPPORTS_BODY_FULLTEXT_ID_SEARCH: bool` (optional) -- if true, the
    orchestrator also fires `search_by_identifier_fulltext(...)` which
    targets the source's parsed body-text index (e.g. OpenAlex's
    `filter=fulltext.search:`). Higher precision than the broad search.
  - `DEFAULT_RATE: float` -- requests per second
  - `async search_by_identifier(session, scheme, value, ...)`
  - `async search_by_title_author(session, title, authors, year, ...)`
  - `async search_by_identifier_fulltext(...)` (optional, opt-in via the
    flag above)

  Mirrors the duplicate-over-abstract pattern used by the sibling crawlers.
- Async throughout via `aiohttp`. Each source has its own `aiolimiter`
  rate limiter (sub-1-RPS sources use the inverted-period form `AsyncLimiter(1, 1/rps)`
  to keep the acquire amount of 1 token valid); tenacity retries on
  transient HTTP errors.
- Scoring + clustering live in [dedupe.py](dedupe.py) so adapters stay
  parser-only and the weighting is tunable in one place.

### Identifiers extracted per platform

| Platform | `doi` | `nct` | `aea_rct` | `osf_guid` | `prereg_url` | Authors? |
|---|---|---|---|---|---|---|
| `aspredicted` | -- | -- | -- | -- | always (`aspredicted.org/<id>`, .pdf stripped) | freeform string -> surnames |
| `osf` | from `raw.attributes` when present | -- | -- | always | -- | -- |
| `zenodo` | always (`doi` + `concept_doi` fallback) | -- | -- | -- | -- | structured `creators[].name` |
| `clinicaltrials` | -- | always (`nct_id`) | -- | -- | -- | -- (sponsor only) |
| `aea-rct` | -- | -- | always (normalised to `AEARCTR-0000000`) | -- | -- | freeform `principal_investigators` -> surnames |

`prereg_url` only dispatches to the `google` source -- bibliographic
sources tokenise URL paths poorly. The other identifiers (DOI, NCT, AEARCTR,
OSF GUID) are tried against every source whose `SUPPORTS_FULLTEXT_ID_SEARCH`
is true. Pre-regs without any strong identifier fall back to title+author.

## Scoring

Every candidate is scored 0--1 in [dedupe.py](dedupe.py). Four components,
all 0--1:

| Component | What it measures |
|---|---|
| `identifier_hit` | 1.0 iff the pre-reg's identifier (NCT/AEARCTR/OSF GUID/DOI) appears verbatim in the candidate's title, abstract, snippet, or DOI; 0.0 otherwise |
| `title_sim` | `rapidfuzz.fuzz.token_set_ratio` between normalised titles (lower-cased, punctuation stripped, leading "The " dropped, ASCII-folded) |
| `author_overlap` | `|surnames(query) ∩ surnames(candidate)| / |surnames(query)|`; dropped from the weighted sum when the query has no authors (OSF, ClinicalTrials) |
| `year_ok` | 1.0 if `candidate.year >= registration.year`; 0.5 within 1 year before (late-registration grace); 0.0 otherwise; missing year -> 0.5 (neutral) |

Weights:

- **Identifier methods** (`identifier_doi`, `identifier_nct`,
  `identifier_aea_rct`, `identifier_osf_guid`):
  `0.9 * identifier_hit + 0.1 * title_sim`.
- **Body-fulltext identifier methods** (`identifier_fulltext_nct`,
  `identifier_fulltext_aea_rct`, `identifier_fulltext_osf_guid`,
  `identifier_fulltext_prereg_url`): `0.95 * identifier_hit + 0.05 * title_sim`.
  These come from queries that hit a source's indexed body text (e.g. OpenAlex
  `filter=fulltext.search`), so `identifier_hit` is trusted to be 1.0 — the
  ID is typically in methods/footnotes, not the title/abstract we have at
  hand to verify against.
- **Title methods with authors** (`title_author`):
  `0.5 * title_sim + 0.3 * author_overlap + 0.2 * year_ok`.
- **Title methods without authors** (`title_year`):
  `0.7 * title_sim + 0.3 * year_ok`.

Candidates below `--min-score` (default 0.3) are dropped before storage.

## Cluster keys

`cluster_key` is informational, not destructive -- per-source rows are kept
so coverage is visible. Two candidates share a `cluster_key` when:

1. Both expose the same normalised DOI -> `cluster_key = "doi:<doi>"`, OR
2. Their normalised titles match at `token_set_ratio >= 92` AND they share
   at least one author surname -> `cluster_key = "title:<sha1[:16]>"`.

Otherwise the row is its own singleton (`cluster_key = "src:<source>:<id>"`).

Consumers `GROUP BY cluster_key` to answer "how many distinct papers did
matching find for pre-reg X?".

## Sources

### OpenAlex
No key required. Set `OPENALEX_EMAIL` to enter the polite pool (faster, more
stable). DOI lookups use the canonical `/works/https://doi.org/{doi}`
endpoint; identifier lookups (NCT/AEARCTR/OSF GUID) and title searches use
`/works?search=...` with a `from_publication_date` filter built from the
pre-reg's registration date.

For each non-DOI identifier the orchestrator additionally fires a
`/works?filter=fulltext.search:<id>` query (opt-in via the adapter's
`SUPPORTS_BODY_FULLTEXT_ID_SEARCH` flag, dispatched through
`search_by_identifier_fulltext`). This targets the parsed body text of works
that OpenAlex has fulltext for (PMC + some OA sources) — higher precision
than the broad `?search=` query, narrower coverage. Both queries are kept
because they complement each other; the cross-source `cluster_key` collapses
the same paper if both return it.

### CORE.ac.uk
Get a free API key at <https://core.ac.uk/services/api>. CORE's strength is
that it indexes full text, so it's the best source for finding papers that
*cite* a pre-registration identifier in their methods section. If
`CORE_API_KEY` is unset the adapter logs once and returns no results -- the
rest of the run continues.

### Google Scholar
Two backends, selected by `SCHOLAR_BACKEND`:

- `scholarly` (default): uses the `scholarly` package; sync calls run via
  `asyncio.to_thread`. CAPTCHA triggers a run-scoped cool-down -- subsequent
  Scholar calls return `[]` and the rest of the run keeps going.
- `serpapi`: requires `SERPAPI_KEY`; goes through `https://serpapi.com/search`
  with `engine=google_scholar`. Robust against CAPTCHA; paid.

### Google Web Search
Two backends, selected by `GOOGLE_BACKEND`:

- `cse` (default): Google Custom Search JSON API. Requires
  `GOOGLE_CSE_API_KEY` (from <https://console.cloud.google.com/apis/credentials>)
  and `GOOGLE_CSE_ID` (from <https://programmablesearchengine.google.com/>;
  configure the engine to "Search the entire web"). Free for the first
  100 queries/day, $5/1000 after.
- `serpapi`: SerpAPI's google engine (`engine=google`, distinct from
  `engine=google_scholar`). Requires `SERPAPI_KEY`.

This source's sweet spot is finding a paper that *cites* the pre-reg URL
verbatim in its methods or footnotes. For `aspredicted`, the canonical
URL form (`aspredicted.org/<id>`, with `.pdf` stripped) is registered as
the `prereg_url` identifier and only dispatched to this source -- other
sources tokenise URL paths poorly.

Title+author search is also supported but only runs when an author is
present (to anchor an otherwise-noisy query); `filetype:pdf` is appended
to prune blog/news noise.

### DuckDuckGo
No key required -- this adapter wraps the `ddgs` package (formerly
`duckduckgo_search`), which scrapes DDG's HTML endpoint. Sync calls run
via `asyncio.to_thread`, mirroring the `scholarly` backend.

DDG indexes grey literature that the bibliographic sources miss (lab
pages, dissertation repos, blog summaries, PDFs hosted on personal
sites), so this adapter's value is **title+author search**, which is on
by default (set `DUCKDUCKGO_TITLE_SEARCH=false` to disable).

Identifier search is supported for DOI / NCT / AEARCTR / OSF GUID but
**not for `prereg_url`** -- DDG's web index does not preserve URL paths
(probed 2026-05-16: both quoted and bare `aspredicted.org/<slug>`
queries return generic results about AsPredicted-as-a-platform, not
pages mentioning the specific slug). The orchestrator's `prereg_url ->
google only` routing already handles this; the early-return in
[sources/duckduckgo.py](sources/duckduckgo.py) is belt-and-suspenders.

DDG rate-limits aggressively from a single IP. Default rate is 0.3 rps
(one query every ~3.3s); a process-local cool-down flag turns subsequent
calls into no-ops once `RatelimitException` is raised, so the run keeps
moving with the other sources.

### Scopus
Cookie-injection auth only. Export your session cookies from a logged-in
browser (e.g. with the EditThisCookie extension), save the JSON to
`SCOPUS_COOKIE_FILE`. Cookies expire periodically -- if Scopus starts
returning the login page, refresh the cookie jar.

Running Scopus from a residential IP without an institutional cookie is
likely to trip Elsevier's anti-scraping. If the canary check fails on driver
startup, Scopus is marked unavailable for the run and other sources continue.

One headless Chrome instance is created per `match-batch` invocation
(only when `scopus` is in `--source`). Selenium calls are wrapped in
`asyncio.to_thread`; an `asyncio.Lock` serializes calls per driver.

## Output

### JSONL (default)
- `match-batch` writes `{output}/{platform}_candidates_{YYYYMMDD_HHMMSS}.jsonl`
- `match` writes `{output}/{platform}_{prereg-id}.candidates.jsonl`
- Run summary sidecar at `{output}/run_{run_id}.json`

One `PaperCandidate.to_dict()` per line. `raw` is excluded unless
`--include-raw` is set (mirrors sibling crawlers).

### Postgres (`--dsn`)
Two tables, idempotent schema:

- `paper_candidates` (composite PK on
  `(prereg_platform, prereg_id, source, source_paper_id)`)
- `match_runs` (one row per CLI invocation)

`UPSERT_SQL` uses `ON CONFLICT ... DO UPDATE`, so re-runs refresh in place.
Indexes: `(prereg_platform, prereg_id)`, `doi WHERE doi IS NOT NULL`,
`source`, `cluster_key`, `match_score DESC`.

## Configuration

Loaded from `.env` via `python-dotenv` at the top of `main.py`. All Click
options use `envvar=` so flags override env.

| Env var | Default | Purpose |
|---|---|---|
| `CORE_API_KEY` | (none) | Required for CORE; absent -> CORE is skipped |
| `OPENALEX_EMAIL` | (none) | Polite-pool email for OpenAlex |
| `SCHOLAR_BACKEND` | `scholarly` | `scholarly` or `serpapi` |
| `SERPAPI_KEY` | (none) | Required when `SCHOLAR_BACKEND=serpapi` or `GOOGLE_BACKEND=serpapi` |
| `GOOGLE_BACKEND` | `cse` | `cse` (Custom Search API) or `serpapi` |
| `GOOGLE_CSE_API_KEY` | (none) | Required when `GOOGLE_BACKEND=cse` |
| `GOOGLE_CSE_ID` | (none) | Required when `GOOGLE_BACKEND=cse` |
| `SCOPUS_COOKIE_FILE` | (none) | Path to JSON cookie jar; absent -> Scopus skipped |
| `SCOPUS_HEADLESS` | `true` | `false` to see the browser (debugging) |
| `DUCKDUCKGO_TITLE_SEARCH` | `true` | Off-by-default switch for DDG title+author search |
| `OPENALEX_RPS` / `CORE_RPS` / `SCHOLAR_RPS` / `SCOPUS_RPS` / `GOOGLE_RPS` / `DUCKDUCKGO_RPS` | `8` / `1` / `0.2` / `0.5` / `1` / `0.3` | Per-source rate limit (req/s) |
| `MAX_CONCURRENT_PREREGS` | `4` | Pre-regs in flight at once during `match-batch` |
| `DEFAULT_MIN_SCORE` | `0.3` | Default for `--min-score` |
| `OUTPUT_DIR` | `./data` | Default for `--output` |

## Record-linkage training pipeline

`matching/training/` contains a five-stage pipeline that learns a binary
classifier on `(pre-reg, candidate paper)` pairs and applies it as an
offline re-ranker. The classifier emits a calibrated probability per pair
alongside the existing rule-based `match_score`.

Stages:

```
build_labels.py   →  extract_features.py  →  train_classifier.py  →  classifier.py  →  eval_report.py
   gold + weak       numeric features +       LR + LightGBM with        offline re-rank        per-platform
   positives,        abstract semantic        GroupKFold(prereg_id),    of match-batch         metrics +
   negatives from    similarity (MiniLM),     calibrated, saved as      JSONL → adds           top-1-per-prereg
   labeled pools     pulls candidate          .joblib                    match_probability      CSV
                     abstracts from local
                     openalex PG
```

Run end-to-end:

```bash
# 1. labels (gold = AEA fulltext ≥0.95, weak = AsPredicted title ≥0.95)
python -m training.build_labels \
  --aea data/run_aea_full/aea-rct_candidates_*.jsonl \
  --asp data/run_aspredicted_full/aspredicted_candidates_*.jsonl \
  --out data/training/labels.jsonl

# 2. features (uses local PG openalex for candidate abstracts; cached embeddings)
python -m training.extract_features \
  --labels data/training/labels.jsonl \
  --aea-jsonl data/aea_rct_full.jsonl \
  --out data/training/features.parquet

# 3. train (LR + LightGBM, GroupKFold by prereg_id, calibrated)
python -m training.train_classifier \
  --features data/training/features.parquet

# 4. re-rank an existing match-batch output (adds match_probability per row)
python -m classifier \
  --candidates data/run_aea_full/aea-rct_candidates_*.jsonl \
  --model models/classifier_lgbm_<timestamp>.joblib \
  --aea-jsonl data/aea_rct_full.jsonl \
  --out data/run_aea_full/aea-rct_candidates_with_proba.jsonl

# 5. report
python -m training.eval_report \
  --features data/training/features.parquet \
  --model models/classifier_lgbm_<timestamp>.joblib
```

Every long-running stage uses [`training/heartbeat.py`](training/heartbeat.py)
to write a status snapshot to `training/logs/<stage>.log` at start, every
15 minutes, on every major stage transition, and at exit.

**Caveat on metrics:** the labels themselves are *derived from features*
(`match_method` + `match_score` thresholds), so a model trained on the full
feature set trivially reproduces the labeling rule (F1 ≈ 1.0). For an
honest baseline, retrain with `--exclude-features match_score
is_fulltext_method is_title_method identifier_hit`; the gap between the
two reveals how much new signal `abstract_semantic_sim` and the other
non-rule features add. Numbers from the first end-to-end run are recorded
in [`training/reports/eval_report.md`](training/reports/eval_report.md).

## Tests

```bash
python test_matching.py
```

Plain `assert` runner, same style as `clinicaltrials/test_clinicaltrials.py`.
30 tests covering models, normalization, per-source parsers (against captured
fixtures in [tests/fixtures/](tests/fixtures/)), scoring (including the
body-fulltext weighting branch), dedupe/cluster, and an orchestrator
end-to-end with all adapters monkey-patched.

No network is hit. Postgres tests are skipped from the runner; if you have
Postgres, smoke-test with:

```bash
python main.py init-db --dsn postgresql:///matching_test
```

## Troubleshooting

- **CORE returns nothing every time.** `CORE_API_KEY` not set; logged once
  on first call. Add it to `.env`.
- **Scholar enters cool-down after a few calls.** Expected on `scholarly`
  -- switch to `SCHOLAR_BACKEND=serpapi` for stability, or run in smaller
  batches.
- **`[SKIP] scopus: ...` on startup.** Either `SCOPUS_COOKIE_FILE` is
  unset, the file doesn't exist, or the canary search returned the login
  page (cookies expired). Re-export the cookie jar from a logged-in
  browser.
- **Lots of low-score noise from title searches.** Raise `--min-score`
  (try 0.5 for stricter title matching, 0.7 for very strict).
- **Resume from a previous run.** `match-batch` writes
  `{output}/match_checkpoint_{platform}.json` and reads it back by
  default -- pass `--no-resume` to re-process all pre-regs.
- **Inspect a single result.**
  `python main.py match <platform> <id> --source openalex --include-raw`
  writes a JSONL with the OpenAlex Work object in `raw` for debugging.
