# Pre-registration linkage

Moved from `science-as-data/study-preregistrations` commit
`8c9cfdd12ec90ba8e3e72c4323a09f28b6d64a7c` on 2026-09-15.

- `matching/`: input adapters, candidate retrieval, normalization, scoring,
  clustering, persistence, classifier training, offline tests, and experiments.
- `EDA/`: linked-pair dataset construction and exploratory reports, including
  title and full-text alignment. Paths to `../matching/data/` are preserved.

Registration collection remains in
[study-preregistrations](https://github.com/science-as-data/study-preregistrations).
Supply its JSON/JSONL exports via `--input`, or use the existing PostgreSQL
adapters. Private datasets, credentials, caches, and trained models are not
included in this migration. See [matching/README.md](matching/README.md) for CLI
setup and [EDA/README.md](EDA/README.md) for analysis dependencies.

Historical reports contain exploratory labels and thresholds, not a validated
population crosswalk. The EDA table counts 924 AEA positive pairs spanning 907
registrations; the matching overview used 924 as a registration count. Use the
explicit pair and distinct-registration counts in the EDA report for that stage.
