# Empirical evaluation: matching/

What we learned by running the matcher against real pre-registrations. All
results below come from the same 100-pre-reg sample of AsPredicted records
drawn from the Postgres `aspredicted_registrations` table on 2026-05-16,
with `WHERE title IS NOT NULL AND length(title) > 20` and seeded random
sampling for reproducibility (input checked-out at
`/tmp/match_real/aspredicted_100.jsonl` during the runs documented here).

## The sample

100 distinct AsPredicted IDs, all with substantive titles, mix of the
six-char slug form (`wz27b`) and the hyphenated newer form (`c3yx-tdq2`).
Author strings are AsPredicted's freeform "Name (Affiliation) - email"
shape, multiple per pre-reg, one per line.

## Run 1 -- OpenAlex (title+author baseline)

```bash
OPENALEX_EMAIL=... python main.py match-batch \
  --platform aspredicted --input ../aspredicted_100.jsonl \
  --source openalex --no-resume --min-score 0.3
```

- Wall time: **24 s** (8 rps polite pool, max_concurrent_preregs=4)
- Candidates produced: 1,743

| Best-per-pre-reg score | Count |
|---|---|
| ≥ 0.9 | 5 |
| 0.7 -- 0.9 | 9 |
| 0.5 -- 0.7 | 16 |
| 0.3 -- 0.5 | 51 |
| no match | 19 |

Notes:
- AsPredicted carries no DOI/NCT/AEARCTR; OpenAlex was driven entirely by
  title+author search.
- The 19 no-match cases all had very generic titles (`"Study 6"`,
  `"Group 2"`, `"Allocation Financial Aid_2x2_New"`) -- title-only search
  can't disambiguate.
- Median score 0.386: lots of low-confidence noise inherent to title-only
  matching.

### Bug surfaced during this run

`parse_authors` was treating the email's right-of-`@` segment as the
surname (`anne.berthold@googlemail.com` → `annebertholdgooglemailcom`),
so `author_overlap` was zero on every single candidate -- capping the
max possible score at 0.7 instead of 1.0. Fix:
[normalize.py](normalize.py) now strips emails (`_EMAIL_RE`) and the
trailing ` - ` separator before extracting surnames. After the fix, the
same input produced 6 candidates at score 1.000 (true matches: Crawshaw,
Du, Brito, Lehmann, Zlatev, Gravesteijn) and 9 pre-regs in the
0.7--0.9 confident-match band.

## Run 2 -- Google web URL search (the headline experiment)

> The question: papers often cite the AsPredicted URL verbatim in their
> methods or footnotes. Can a web-search engine find those papers via
> the URL string alone, even when the published title bears no
> resemblance to the registration title?

```bash
GOOGLE_BACKEND=serpapi SERPAPI_KEY=... python main.py match-batch \
  --platform aspredicted --input ../aspredicted_100.jsonl \
  --source google --no-resume --min-score 0.3 \
  --max-concurrent-preregs 2
```

- Wall time: **~30 s**
- SerpAPI queries consumed: exactly **100** (the free monthly tier --
  `GOOGLE_TITLE_SEARCH=false` keeps title-author search opt-in)
- Candidates produced: 44

| Best-per-pre-reg score | Count |
|---|---|
| ≥ 0.9 | **32** |
| 0.7 -- 0.9 | 0 |
| 0.5 -- 0.7 | 0 |
| 0.3 -- 0.5 | 0 |
| no match | 68 |

All 32 hits scored ≥ 0.9 -- there is no middle band because the
identifier-method scoring weight is `0.9 * identifier_hit + 0.1 * title_sim`,
and `identifier_hit` is binary. When the URL is in the result snippet,
we win big; when it isn't, the row is dropped.

### Where Google wins decisively (26 high-confidence findings missed by OpenAlex)

Title-only search has no chance when the published title has been
substantially edited from the registration title. Examples from this
run:

| Pre-reg title | Published title | Score |
|---|---|---|
| Experiments on Experimental Aversion | Revealed preferences for policy experiments | 0.956 |
| Human vs. robot targets for self-disclosure | Motives and Risks of Self-Disclosure to Robots versus Humans | 0.961 |
| To mask or not to mask: Debunking the myths of mask-wearing during COVID19 | Debunking the myths of mask-wearing during COVID-19 (PLOS ONE) | 0.990 |
| Returnable Reciprocity - Study S1 | Returnable Reciprocity: When Optional Gifts Increase ... (SSRN) | 0.983 |
| Different Interventions During Customization to Reduce Abandonment | working-paper-only, no DOI | -- |

### Where Google misses (8 pre-regs OpenAlex caught but Google didn't)

Either the paper exists but doesn't cite the AsPredicted URL in its
indexed text (citation in a supplement, or Google hasn't crawled the
body yet), or the URL form is non-canonical.

### Surprise: URL-form tolerance

Some AsPredicted records use the legacy `aspredicted.org/blind.php?x=jd8jz9`
form rather than `aspredicted.org/jd8jz9`. Google still matched them at
0.99 -- modern Google phrase matching is fuzzy enough to bridge
`/jd8jz9` and `?x=jd8jz9` when surrounded by `aspredicted.org`.

## Run 3 -- DuckDuckGo (title-search baseline; free)

```bash
python main.py match-batch \
  --platform aspredicted --input ../aspredicted_100.jsonl \
  --source duckduckgo --no-resume --min-score 0.3 \
  --max-concurrent-preregs 1
```

- Wall time: **~9 min** (0.3 rps; ddgs federates across many engines
  per query, so each call is ~5-10 s)
- Candidates produced: 157

| Best-per-pre-reg score | Count |
|---|---|
| ≥ 0.9 | 0 |
| 0.7 -- 0.9 | 2 |
| 0.5 -- 0.7 | 13 |
| 0.3 -- 0.5 | 18 |
| no match | 67 |

### Bug surfaced during this run

`AsyncLimiter(0.3, 1)` is invalid: max_rate=0.3 < acquire amount of 1,
so every call raised `Can't acquire more than the maximum capacity` and
the batch returned 0 candidates in ~0.5 s. Fix:
`orchestrator.build_rate_limiters` now inverts the period for sub-1-RPS
sources -- `AsyncLimiter(1, 1/rps)` -- which is the valid form for one
token every `1/rps` seconds. Scholar (0.2 rps) and Scopus (0.5 rps)
benefit too.

### Why DDG underperforms here

- **URL search doesn't work at all.** A probe confirmed that DDG's
  index does not preserve URL paths -- both quoted and bare
  `aspredicted.org/<slug>` queries return the same generic results
  about AsPredicted-as-a-platform, regardless of slug. The
  orchestrator now skips DDG for the `prereg_url` scheme.
- **Title-search caps at 0.7** because DDG's snippets don't surface
  author names, so `author_overlap` cannot be computed. With weights
  `0.7 * title_sim + 0.3 * year_ok`, the maximum reachable score is
  `0.7 * 1.0 + 0.3 * 1.0 = 1.0` in theory but the snippets rarely
  have a year either, so most candidates lose `year_ok` and cap lower.
- **Zero unique findings.** Every DDG high-confidence hit was also
  found by OpenAlex or Google. DDG adds essentially no novel coverage
  for the AsPredicted -> paper task.

The adapter stays in the tree (free fallback for users without API
keys, and could prove more useful for OSF/Zenodo where pages on grey
literature sites are more common) but **defaulting it off** would be
defensible.

## Combined coverage

Union of high-confidence findings across the three sources:

| Source set | Threshold | Pre-regs caught |
|---|---|---|
| OpenAlex alone | ≥ 0.7 | 14 |
| Google alone | ≥ 0.9 | 32 |
| DDG alone | ≥ 0.7 | 2 |
| **OpenAlex ∪ Google ∪ DDG** | -- | **40 / 100** |
| Google-only (not in OA, not in DDG) | -- | 26 |
| OpenAlex-only (not in Google, not in DDG) | -- | 8 |
| DDG-only | -- | 0 |
| All three sources agree | -- | 2 |

The two signals -- URL citation (Google) and bibliographic title
similarity (OpenAlex) -- are highly complementary, not redundant.

## Cost

| Source | This experiment | Per 10k pre-regs (extrapolated) |
|---|---|---|
| OpenAlex | $0 (polite pool, email-identified) | $0 |
| Google (SerpAPI free tier) | $0 (100/mo cap) | ~$50 / 10k (5k pay tier) |
| Google (CSE free tier) | n/a | $50 / 10k after first 1k/day |
| DuckDuckGo | $0 | $0 |

For a full sweep of the 23k AsPredicted live records, SerpAPI cost would
be ~$115 (23k queries @ $5/1k). Manageable for a one-off but worth
batching by `--limit` to control burn rate.

## What this means for the matching design

1. **URL-citation search is the dominant signal for AsPredicted.**
   Title-author bibliographic search has a structural ceiling because
   ~40% of confirmed publications rewrite the title between registration
   and publication. The URL doesn't lie.
2. **Run Google and OpenAlex together.** Their high-confidence findings
   barely overlap -- a 6 / 40 intersection in the 100-prereg sample.
3. **DDG title-search is a no-op in practice.** Keep the adapter for
   completeness but don't put it in the default `--source` set for
   AsPredicted. (It may earn its keep for OSF/Zenodo runs once those
   are tested.)
4. **CORE and Scholar were not exercised here** because they're more
   useful for the bibliographic-identifier platforms (ClinicalTrials,
   AEA RCT). When NCT/AEARCTR IDs are present, the URL-citation route
   isn't needed -- the canonical identifier appears in registered-papers
   metadata directly.
5. **OpenAlex's body-fulltext path** (`filter=fulltext.search:<id>`,
   wired through `search_by_identifier_fulltext` and the
   `IDENTIFIER_FULLTEXT_*` scoring branch) is the OpenAlex analogue of
   URL-citation matching for the platforms that have indexable IDs.
   Not run on AsPredicted (no usable identifier) but will be the
   primary signal on the next batch against ClinicalTrials.

## Reproducing

```bash
# 1. Sample 100 records
python -c "
import asyncio, json, psycopg, random
async def main():
    conn = await psycopg.AsyncConnection.connect('postgresql:///aspredicted')
    async with conn.cursor() as cur:
        await cur.execute('''
            SELECT DISTINCT ON (id) id, url, title, authors, created_date,
                   source, wayback_timestamp
            FROM aspredicted_registrations
            WHERE title IS NOT NULL AND length(title) > 20
            ORDER BY id, source DESC, wayback_timestamp DESC''')
        rows = await cur.fetchall()
    await conn.close()
    random.seed(42)
    sampled = random.sample(rows, 100)
    with open('aspredicted_100.jsonl', 'w') as f:
        for r in sampled:
            f.write(json.dumps({
                'id': r[0], 'url': r[1], 'title': r[2], 'authors': r[3],
                'created_date': str(r[4]) if r[4] else None,
                'source': r[5], 'wayback_timestamp': r[6],
            }) + chr(10))
asyncio.run(main())
"

# 2. Run each source (see the three commands in Runs 1-3 above)
# 3. Analyze via the snippet in matching/test_matching.py -> the
#    repository's match-batch outputs are stable JSONL with PaperCandidate
#    rows, so any pandas / polars / jq workflow works.
```

---

# Round 2 (2026-05-16 / 17 / 18) — full crawls, classifier pipeline, SerpAPI URL-citation labels

The first round (above) ran 100-prereg sweeps to characterise each source.
Round 2 scales up: crawl the full AEA RCT and AsPredicted corpora through
OpenAlex, use the high-confidence hits as training labels, build a
classifier pipeline, then add SerpAPI URL-citation as an independent
second labeling channel for AsPredicted.

## Inputs

| Corpus | Source | Records |
|---|---|---|
| AEA RCT | `aea-rct/data/trials.json` → converted to `matching/data/aea_rct_full.jsonl` | 11,746 |
| AsPredicted | `postgresql:///aspredicted` (streamed via `--prereg-dsn`) | 25,436 |

## What we built (new code)

| File | Purpose |
|---|---|
| `matching/sources/openalex.py` — `search_by_identifier_fulltext` + `_fulltext_query_for_scheme` | OpenAlex body-text identifier search via `filter=fulltext.search:`; for `prereg_url` schemes the value is rewritten to `<slug> preregistered` (empirically the only form that matches AsPredicted URL citations). Gated on `SUPPORTS_BODY_FULLTEXT_ID_SEARCH = True`. |
| `matching/training/heartbeat.py` | Background-thread status logger: writes JSON-line snapshots to `training/logs/<stage>.log` at start, every 15 min, on stage transitions, and on exit. |
| `matching/training/build_labels.py` | Reads match-batch JSONLs, extracts (prereg, candidate, label) triples. Positives = AEA fulltext≥0.95 OR AsPredicted title_author≥0.95. Negatives = all other rows from pre-regs that have ≥1 positive. |
| `matching/training/embeddings.py` | `sentence-transformers/all-MiniLM-L6-v2` wrapper with SHA256-keyed disk cache. |
| `matching/training/extract_features.py` | Joins labeled pairs against prereg metadata (AEA JSONL + AsPredicted PG `hypothesis/dependent_variable/analyses`) and candidate metadata (local OpenAlex PG `openalex.works.abstract_inverted_index`), computes 14 numeric features incl. `abstract_semantic_sim`, writes parquet. |
| `matching/training/train_classifier.py` | LogReg + LightGBM with GroupKFold(prereg_id) CV, calibrated, optional `--exclude-features` for honest-baseline runs. |
| `matching/classifier.py` | Offline re-ranker: loads a saved `.joblib`, scores a match-batch JSONL, writes the same rows + a `match_probability` field. |
| `matching/training/eval_report.py` | Generates `eval_report.md` + `per_prereg_best_match.csv` from a trained model. |
| `matching/training/serpapi_probe.py` | SerpAPI Google search for `"aspredicted.org/<slug>"`. Async + AsyncLimiter for per-hour rate cap; supports `--ids-from-failed` to resume a prior probe's 429'd IDs. |
| `matching/training/serpapi_filter.py` | Turns raw SerpAPI organic results into labeled pairs: drops self-links to aspredicted.org, keeps academic/preprint/PDF domains, requires either a long title OR ≥0.25 MiniLM cosine sim against the prereg for short (≤5 char) slugs. |
| `matching/scripts/autopilot_openalex.sh` | Shell wrapper that orchestrated the original budget-aware OpenAlex match-batch runs (sleep-until-reset + 429-watchdog). Now superseded by the paid OpenAlex API key, but left in place for any future free-tier work. |

## OpenAlex full AEA RCT crawl (paid API key)

Ran `match-batch --platform aea-rct --source openalex` on all 11,746
records. Two passes; the first stopped at the free-tier daily budget cap,
the second resumed under a paid key with $25 → $80 monthly top-ups.

- **Pre-regs processed: 11,743 / 11,746 (99.97%)**
- Output: `data/run_aea_full/aea-rct_candidates_*.jsonl` (~138 MB total)
- 137,782 candidate rows across 8,845 distinct pre-regs (75% with ≥1
  candidate)
- **1,199 high-confidence `identifier_fulltext_aea_rct` rows across
  907 pre-regs**, score range 0.95–1.00 (every fulltext hit cleared the
  threshold)
- 838 of those clusters are *fulltext-only* (the broad `?search=` path
  missed them — the body-text index is the load-bearing signal)
- Cost: ~$25 of API quota; total time ~75 min across the two passes

This is the gold positive set for AEA RCT training labels: 924 distinct
prereg-paper pairs (build_labels picks one best positive per prereg).

## OpenAlex AsPredicted crawls (two attempts)

### Attempt 1: URL form (2026-05-17 morning)

Ran `match-batch --platform aspredicted --source openalex` on ~9,030
records (stopped early when we observed 0 fulltext positives). The
adapter was sending `filter=fulltext.search:aspredicted.org/<slug>`.

- **0 fulltext positives** across 9,030 pre-regs
- 180,406 title_author rows (the noise pool)
- 239 pre-regs with title_author ≥0.95 — these became the *weak* AsPredicted positives

Diagnosis via probes: OpenAlex tokenises URL paths on dots/slashes, so
`aspredicted.org/22dq47` matches neither as a phrase nor as a multi-token
AND. Tested all three forms (`aspredicted.org/22dq47`,
`aspredicted org 22dq47`, bare `22dq47`) — the first two return zero, the
bare slug 503s (too broad). The conclusion: OpenAlex's body-fulltext
index does not contain AsPredicted URL citations in a tokenisable form.

### Attempt 2: `<slug> preregistered` form (2026-05-17 afternoon)

Modified `_fulltext_query_for_scheme` to send `<slug> preregistered` for
`prereg_url` (empirically the only form with hits in a 200-sample probe:
`hx2y8a preregistered` returned the expected "Who accepts nudges" paper;
`hx2y8a` alone returned 503).

Re-ran on AsPredicted, parallel concurrency=8, ~9,613 pre-regs processed
before we stopped the run. Result: **still 0 fulltext positives**, while
a sequential 50-ID probe over the same pre-regs returned 3 fulltext
positives.

Diagnosis: **OpenAlex load-sheds fulltext.search under our concurrent
load by returning HTTP 200 with empty `results` instead of 503.** The
orchestrator's per-source try/except swallows the empty result as "no
candidates" and the checkpoint marks the prereg done. No log line.
Sequential probes don't hit the load-shed.

Cost: ~$19 burned. The match-batch is paused at 9,613 / 25,436 (37%).
The title_author rows from this partial run are kept and used as the
negative pool; the fulltext rows are absent (0) for reasons documented
above.

**Final call:** OpenAlex is not a viable fulltext-identifier path for
AsPredicted — the URL signature isn't in OpenAlex's indexed text the way
it is for AEARCTR-XXXXXXX. The 248 AsPredicted positive labels we have
from this corpus are all weak title-overlap matches.

## SerpAPI URL-citation as the independent AsPredicted channel

Hypothesis: papers citing an AsPredicted prereg quote the URL verbatim
(`aspredicted.org/<slug>` or `.pdf` variant) somewhere in the open web,
even when that text doesn't make it into OpenAlex's parsed body index.
Google's web index does preserve URL fragments.

### Setup

- SerpAPI Developer plan ($75/mo) — 5,000 searches/month, **1,000/hour
  hard cap**
- Query: `q="aspredicted.org/<slug>"` (quoted), `engine=google`, top 10 results
- Key in `matching/.env` as `SERPAPI_KEY` (gitignored), source file
  `matching/serpapi.txt` also gitignored

### Probe 1: 100 random slugs (offset 0 by md5)

- 100 calls, ~$1.50 burn
- **43 / 100 raw hit rate** (Google returned ≥1 organic result)
- 24 of those top-1 hits were `aspredicted.org` *self-links* (the prereg
  page indexed) — not useful as labels
- 18 of those 24 had a *real citing paper* at position 2+ (recoverable)
- After filtering self-links and walking positions 1–5: **35 / 100
  pre-regs had ≥1 useful academic-domain hit**
- ~3 false positives in the 35 (short-slug OCR collisions — e.g.
  `vu3u3` → 1990s DTIC corrosion report). Precision ≈ 90%.

### Filter design (`serpapi_filter.py`)

1. Drop `aspredicted.org` self-links.
2. Keep only academic / preprint server / institutional repository / `.pdf` URLs.
3. For slugs ≤5 chars, require *either* a long title (>30 chars) *or*
   MiniLM cosine sim ≥0.25 between the prereg text and the result's
   title+snippet. This kills the OCR collisions.

### Probe 2: 5,000 slugs (offset 300 by md5; disjoint from probe 1)

Ran at concurrency=8 — saturated the hourly cap after 1,032 calls.

- 1,032 / 5,000 calls succeeded
- 488 raw hits (47.3% on the OK calls)
- After filter: **363 pre-regs / 577 positive rows kept** (110 with
  extractable DOI)
- Top domains: ResearchGate, ScienceDirect, OSF, Wiley, SSRN, PsycNet,
  arxiv, T&F, Frontiers, Springer, Cambridge, OUP, Nature
- Extended the probe with `--ids-from-failed` + `--per-hour-limit 999`
  to throttle properly

### Probe 3: throttled resume of the 3,968 failed IDs

- Paced at exactly 999/hour via `AsyncLimiter(1, 3600/999)`
- 3,492 / 3,968 succeeded over ~4 h (476 hit the monthly cap at the end)
- 1,568 raw hits (44.9%)
- After filter: **1,161 pre-regs / 1,885 positive rows kept**

### Merged SerpAPI set

`data/training/serpapi_positives_all.jsonl`:

- **2,462 positive rows / 1,524 distinct AsPredicted pre-regs**
- 462 with extractable DOI (URL-resolvable to OpenAlex Work for full
  featurisation)
- Top domains unchanged from probe 2

## Headline numbers across both platforms (end of round 2)

| Platform | Source | Distinct pre-regs with ≥1 positive | Positive rows |
|---|---|---|---|
| AEA RCT | OpenAlex `fulltext.search:AEARCTR-XXXXXXX` | 924 | 924 |
| AsPredicted | OpenAlex `title_author ≥0.95` (weak) | 246 | 248 |
| AsPredicted | SerpAPI `"aspredicted.org/<slug>"` (strong, URL citation) | 1,524 | 2,462 |
| AsPredicted | union (14 cross-source overlap) | **1,756** | **2,710** |
| **Both** | | **2,680** | **3,634** |

## Classifier pipeline (v1, trained on the pre-SerpAPI label set)

Pipeline at the time of training: AEA fulltext + AsPredicted weak title
positives only (1,172 positives across 1,153 pre-regs; 19,481 negatives).

| Run | F1 | AEA F1 | AsPredicted F1 | Notes |
|---|---|---|---|---|
| Full features (LR) | 0.996 | 0.998 | 0.990 | rule leakage — model learns the labeling rule's surface features (`match_score`, method one-hots, `identifier_hit`) |
| Full features (LGBM) | 0.998 | 1.000 | 0.992 | same |
| Stripped features (LR) | 0.55 | 0.59 | 0.04 | LR can't generalise without rule features (AsPredicted broken) |
| **Stripped features (LGBM)** | **0.61** | **0.54** | **0.99** | honest baseline — `title_sim` + `abstract_semantic_sim` + `author_overlap` + `year` |

Stripped-feature AsPredicted F1 = 0.99 is *also* leakage of a sort: the
positives were defined by `title_sim ≥0.95`, and `title_sim` is still a
feature. So the AsPredicted leakage couldn't be fully removed without
rebuilding the labels. The new SerpAPI-derived labels fix this — they're
independent of `title_sim`.

Saved bundles:

- `models/classifier_lgbm_20260517_165444.joblib` — full features
- `models/classifier_lgbm_20260517_165540.joblib` — stripped (honest)
- `models/classifier_logreg_*` — corresponding LR versions

## Costs spent (round 2)

| Service | Spent | Notes |
|---|---|---|
| OpenAlex API | ~$80 paid | $0 monthly free tier exhausted on day 1; paid key topped up to $80 |
| SerpAPI | $0 marginal (within $75/mo Developer plan) | 5,000 / 5,000 monthly searches used |

## What's pending (paused per user 2026-05-18)

1. **Subsample AsPredicted positives to ~950** to roughly balance with
   AEA's 924 (avoids class imbalance teaching the classifier
   "AsPredicted ≠ positive"). The full 1,756 stays in the JSONL; the
   subsample is at train time only.
2. **Rebuild `labels.jsonl`** to include the new SerpAPI source rows as
   positives. Pre-conditions: decide what to do with the **1,063 SerpAPI
   positives that lack an extractable DOI** — drop, keep with
   `semantic_sim = NaN`, or do a Crossref reverse-DOI resolution pass.
3. **Re-extract features** for the expanded label set. The SerpAPI rows
   need a candidate-side representation (DOI when available; URL hash
   otherwise) and a way to compute `abstract_semantic_sim` without a
   parsed OpenAlex abstract.
4. **Re-train** + compare against v1. Expectations:
   - Stripped-feature AsPredicted F1 should *drop* from 0.99 to
     something more realistic, because the SerpAPI positives don't have
     trivially-high `title_sim`. That's a *good* outcome — it means we
     finally have an honest evaluation.
   - The classifier may finally add value beyond the rule.

## Open design micro-question (blocking step 2 above)

For the **1,063 / 1,524 SerpAPI positives without a DOI**, three options:

| Option | Pros | Cons |
|---|---|---|
| **(a) Drop them** | Cleanest features (all candidates have abstracts); easy | Throws away ~70% of new gold |
| **(b) Keep with `semantic_sim = NaN`** | Use all the data; model learns missing-feature handling | Adds heterogeneity; need to handle NaN in LGBM (native) and LR (impute) |
| **(c) Crossref reverse-DOI lookup** | Recovers most into option-(a) regime | Extra ~1,000 HTTP calls; some URLs (lab pages, theses) genuinely don't have DOIs |

Pre-conditional defaults if you say "proceed with defaults": (a) — drop
non-DOI for v2, revisit if v2 underperforms v1 on AsPredicted.

## Reproducing round 2

```bash
cd matching && source .venv/bin/activate && set -a && source .env && set +a

# AEA RCT full crawl
python -u main.py match-batch --platform aea-rct \
  --input data/aea_rct_full.jsonl \
  --source openalex --output data/run_aea_full \
  --max-concurrent-preregs 8

# AsPredicted SerpAPI probes
python -m training.serpapi_probe --n 100 --offset 200 \
  --out data/aspredicted_serpapi_probe_100.jsonl
python -m training.serpapi_probe --n 5000 --offset 300 \
  --out data/aspredicted_serpapi_5000.jsonl --concurrency 8
python -m training.serpapi_probe \
  --ids-from-failed data/aspredicted_serpapi_5000.jsonl \
  --per-hour-limit 999 --out data/aspredicted_serpapi_5000_resume.jsonl

# Filter SerpAPI to positives
python -m training.serpapi_filter \
  --probe data/aspredicted_serpapi_5000.jsonl \
  --out data/training/serpapi_positives_partial.jsonl
python -m training.serpapi_filter \
  --probe data/aspredicted_serpapi_5000_resume.jsonl \
  --out data/training/serpapi_positives_resume.jsonl
# Then dedupe-merge with the inline snippet in this doc.

# Train classifier (v1)
python -m training.build_labels \
  --aea data/run_aea_full/aea-rct_candidates_*.jsonl \
  --asp data/run_aspredicted_full/aspredicted_candidates_*.jsonl \
  --out data/training/labels.jsonl
python -m training.extract_features \
  --labels data/training/labels.jsonl \
  --aea-jsonl data/aea_rct_full.jsonl \
  --out data/training/features.parquet
python -m training.train_classifier \
  --features data/training/features.parquet --out-dir models
# honest baseline
python -m training.train_classifier \
  --features data/training/features.parquet --out-dir models \
  --exclude-features match_score is_fulltext_method is_title_method identifier_hit
```

All long-running stages emit `training/logs/<stage>.log` with a
`Heartbeat` snapshot every 15 minutes.

