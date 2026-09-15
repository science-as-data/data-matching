# EDA — positives from AEA-RCT and AsPredicted

Exploratory data analysis of the **positive** (pre-registration →
candidate-paper) matches produced by the `matching/` pipeline.

## Layout

```
EDA/
├── README.md                  # this file
├── REPORT.md                  # main: structural EDA on positives
├── REPORT_TEMPORAL.md         # diversity, alignment, LLM era (titles)
├── REPORT_PDF.md              # alignment via full-text PDFs
├── build_dataset.py           # data/positives.parquet
├── build_prereg_corpus.py     # data/prereg_corpus.parquet
├── build_embeddings.py        # MiniLM vectors for preregs + papers
├── build_pdf_corpus.py        # parse 909 cached PDFs → text parquet
├── build_pdf_embeddings.py    # MiniLM over PDF abstract/results/chunks
├── eda.py                     # generates REPORT.md
├── temporal_analysis.py       # generates REPORT_TEMPORAL.md
├── pdf_similarity_analysis.py # generates REPORT_PDF.md
├── data/
│   ├── positives.parquet
│   ├── prereg_corpus.parquet
│   ├── pdf_corpus.parquet
│   ├── prereg_to_pdf.parquet
│   └── embeddings/
│       ├── prereg.npy + prereg_index.parquet
│       ├── paper.npy  + paper_index.parquet
│       ├── pdf_abstract.npy + pdf_abstract_index.parquet
│       ├── pdf_results.npy  + pdf_results_index.parquet
│       └── pdf_chunks.npy   + pdf_chunks_index.parquet
├── figures/                   # PNG figures referenced from each report
└── tables/                    # CSV tables behind each figure
```

## What counts as a "positive"

Three streams are stitched together in `data/positives.parquet`:

| Stream | Platform | Definition |
|---|---|---|
| `openalex` | aea-rct | `match_method == identifier_fulltext_aea_rct` and `match_score >= 0.95` |
| `openalex` | aspredicted | `match_method in {title_author, title_year}` and `match_score >= 0.95` |
| `serpapi_google` | aspredicted | Google result whose body cites `aspredicted.org/<slug>`, filtered to academic / preprint / repo hosts |

The OpenAlex positives come from
[`matching/data/training/labels.jsonl`](../matching/data/training/labels.jsonl)
(see `matching/training/build_labels.py` for the thresholds). The
SerpAPI positives come from
[`matching/data/training/serpapi_positives_all.jsonl`](../matching/data/training/serpapi_positives_all.jsonl)
(see `matching/training/serpapi_filter.py`).

For each row we also enrich with:
- `venue` / `pdf_url` (re-joined from the candidate dump, since
  `labels.jsonl` drops them);
- `publisher` + `field_family` (looked up from the DOI registrant
  prefix — `10.1257` → AEA economics, `10.1037` → APA psychology, etc.);
- `registered_year` (for AEA, parsed from `first_registered_on`);
- `field_proxy` (a coarse host classification used for the SerpAPI
  rows: publisher / preprint / institutional / repo / web_other).

## Running the pipeline

```bash
# from data-matching/preregistrations/
/path/to/matching/.venv/bin/python EDA/build_dataset.py   # rebuilds parquet
/path/to/matching/.venv/bin/python EDA/eda.py             # rebuilds report
```

Install the optional analysis dependencies from `requirements-analysis.txt` in
this directory; a newly created matching environment does not include them.

## Headline numbers

- **AEA-RCT**: 924 OpenAlex positives covering 907 unique pre-regs
  and 838 unique papers.
- **AsPredicted**: 2,710 positives (248 OpenAlex + 2,462 SerpAPI)
  covering 1,756 unique pre-regs and 2,346 unique papers.
- AEA is dominated by economics imprints (AEA / NBER / SSRN) with a
  long tail of multidisciplinary publishers; AsPredicted is dominated
  by psychology and social-sciences journals plus preprint servers.
- Median AEA pre-reg → publication lag (where dates are available)
  is **2 years** (IQR 1–3); the upstream AEA dump only records a date
  for ~9% of records, so the figure is suggestive.

Reports:
- [`REPORT.md`](./REPORT.md) — structural EDA on positives.
- [`REPORT_TEMPORAL.md`](./REPORT_TEMPORAL.md) — semantic diversity
  of preregs over time, prereg ↔ paper *title* alignment, LLM-release
  overlay, pre-/post-ChatGPT shift.
- [`REPORT_PDF.md`](./REPORT_PDF.md) — same alignment question but
  using the full text of the 875 cached PDFs (abstract, results
  section, chunk-max of the body) instead of the title only.
- [`REPORT_CAUSAL.md`](./REPORT_CAUSAL.md) — extract a regex-based
  causal graph from each pre-reg and matched paper, compare via
  node / edge Jaccard with embedding-fuzzy node matching, against a
  random-pair baseline; track over time with LLM-release overlay.
- [`REPORT_CONFIRMATION.md`](./REPORT_CONFIRMATION.md) — rhetorical
  hypothesis-confirmation analysis: count *as-predicted* / *contrary
  to* / *no significant effect* / *partially supported* phrase
  families in each matched paper, build a per-paper confirmation
  index, and track it over time with the LLM overlay.
