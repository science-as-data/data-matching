# Data matching

Methods and software for linking records across scholarly data sources within [Science as Data](https://github.com/science-as-data).

## Status and scope

This repository establishes a dedicated home for data matching work. It currently contains project documentation; no matching implementation or validated crosswalk release is included yet.

The existing OpenAlex–Scopus journal matching workflow remains in the [OpenAlex repository](https://github.com/science-as-data/openalex/tree/main/matching). That workflow is under development and uses ISSNs, normalized titles, and scored candidate pairs, with ambiguous pairs routed to review. Its unit of matching is the journal or source record.

## Methodological considerations

Analyses using matched records should document:

- The source releases, identifiers, and unit of matching.
- Candidate generation, scoring rules, and review decisions.
- Unmatched records, ambiguous matches, and evaluation procedures.
- Source coverage intervals and the treatment of multiple discipline assignments.
- The code revision and inclusion criteria used for each analysis.

Matching individual articles, authors, or institutions is not implemented in this repository.

## Related materials

- [Existing journal matching workflow and evaluation guide](https://github.com/science-as-data/openalex/blob/main/matching/README.md)
- [Science as Data website source](https://github.com/science-as-data/website)
