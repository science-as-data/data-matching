#!/usr/bin/env bash
# Full pipeline: apply migration 001 if absent, stage arXiv articles, build pairs, verify.
# Usually started through scripts/tmux.sh. Each step stops the pipeline on failure.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
export ARXIV_DATABASE_URL="${ARXIV_DATABASE_URL:-host=localhost dbname=arxiv user=simone}"
export OPENALEX_DATABASE_URL="${OPENALEX_DATABASE_URL:-host=localhost dbname=openalex user=simone}"
OPENALEX_RELEASE="${OPENALEX_RELEASE:-2026-03-30}"
stamp="$(date -u +%Y-%m-%dT%H%M%SZ)"
mkdir -p "$root/reports"
# Optional first argument: append all output to this log file as well.
if [[ $# -gt 0 ]]; then exec > >(tee -a "$1") 2>&1; fi

say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

say "pipeline start (OpenAlex release $OPENALEX_RELEASE)"
applied="$(psql "$OPENALEX_DATABASE_URL" -X -At -c "SELECT to_regclass('matching.arxiv_openalex_runs') IS NOT NULL")"
if [[ "$applied" != t ]]; then
    say "applying sql/001_schema.sql"
    psql "$OPENALEX_DATABASE_URL" -X -v ON_ERROR_STOP=1 -f "$root/sql/001_schema.sql"
fi

say "stage"
python3 "$here/stage_arxiv.py" --execute
say "build"
python3 "$here/build_pairs.py" --openalex-release "$OPENALEX_RELEASE" --execute
say "verify"
python3 "$here/verify.py" --output "$root/reports/$stamp-verification.json" > /dev/null
say "pipeline complete; report: reports/$stamp-verification.json"
