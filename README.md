# Data matching

Cross-source record linkage for [Science as Data](https://github.com/science-as-data): connecting registrations, papers, journals, and other research entities while retaining evidence and uncertainty.

## Scope and ownership

This repository owns linkage methods, candidate generation, crosswalks, review, evaluation, and analyses of linked records across any data sources. Source repositories own data collection and source-specific schemas. A linkage can represent identity (the same paper in two catalogs), a relationship (a registration and a resulting paper), or a journal crosswalk; these must not be treated as interchangeable.

## Linkage map and status

| Connection | Unit | Current evidence |
|---|---|---|
| OSF / AsPredicted / AEA RCT / ClinicalTrials.gov / Zenodo → OpenAlex, CORE, and web sources | Registration–candidate paper | Implemented adapters, retrieval, scoring, clustering, JSONL/PostgreSQL persistence, and offline tests in `preregistrations/matching/` |
| AEA RCT → OpenAlex | Registration–paper | Historical full-text identifier-search experiments and linked-pair analyses |
| AsPredicted → OpenAlex / Google results | Registration–paper | Historical title/author and registration-URL citation experiments and linked-pair analyses |
| OpenAlex ↔ Scopus | Journal/source | Existing ISSN/title workflow remains in the [OpenAlex repository](https://github.com/science-as-data/openalex/tree/main/matching); under development |
| OpenAlex ↔ arXiv | Paper identity | Location-URL and DOI routes, PostgreSQL pairs in `matching`, verifier, and disposable-cluster tests in [`arxiv-openalex-papers/`](arxiv-openalex-papers/README.md); no title or author matching |

OSF and CORE adapters being implemented does not establish corpus-level linkage quality. No universal matching accuracy or complete linked dataset is claimed.

## Layout and development

- [`preregistrations/matching/`](preregistrations/matching/README.md): matching code, source adapters, classifier training, fixtures, and experiments migrated from study-preregistrations.
- [`preregistrations/EDA/`](preregistrations/EDA/README.md): linked-pair analyses and historical reports.
- [`preregistrations/README.md`](preregistrations/README.md): migration provenance and data boundaries.
- [`arxiv-openalex-papers/`](arxiv-openalex-papers/README.md): arXiv article ↔ OpenAlex work pairs in schema `matching` of the `openalex` database.

```bash
cd preregistrations/matching
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_matching.py
python main.py --help
```

Tests use fixtures and stubbed source calls. Live searches require separate credentials and may consume quotas. For training and EDA, install `../EDA/requirements-analysis.txt` into the matching environment. Existing data exports must be supplied separately.

## Adding a linkage

Create a directory named for its sources and matching unit. Document source releases, identifiers, candidate generation, scoring, ambiguous and unmatched records, evaluation denominators, and provenance. Preserve many-to-many relationships where appropriate. Keep raw data, credentials, cached responses, and trained models out of Git.

Publish only the evaluation actually performed: a score or weak training label is not independent evidence that a pair is correct. Include reproducible offline checks and clearly distinguish implemented routes, measured outcomes, and planned work.
