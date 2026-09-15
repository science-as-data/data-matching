"""Extract structured text from the cached PDFs.

Reads every `*.pdf` under `matching/data/fulltext/pdfs/`, walks its
pages with PyMuPDF, and writes a parquet table with one row per work:

    work_id, n_pages, n_chars, abstract, results_section,
    intro_head, chunks (list[str] of evenly-spaced fulltext windows)

Heuristics:
  - **abstract**: text between an "Abstract" header (case-insensitive,
    line-anchored) and the next major heading (Introduction / Method
    / Background). Falls back to the first 2,000 characters of the PDF.
  - **results_section**: first occurrence of a line that *starts* with
    "Results", "Findings", "Main Results", or "Empirical Results"
    (regex anchored to start-of-line to avoid inline mentions), then
    captures up to MAX_SECTION_CHARS (~6k) until the next major
    heading. None if no header is found.
  - **chunks**: N_CHUNKS evenly-spaced ~CHUNK_CHARS windows across
    the fulltext (skipping the first 1k chars which are usually the
    title/affiliations). Used for chunk-max similarity.

Output: EDA/data/pdf_corpus.parquet (~909 rows)
Also writes: EDA/data/prereg_to_pdf.parquet — the (prereg_platform,
prereg_id, work_id) mapping from the manifest, restricted to PDFs we
actually have on disk.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "matching" / "data" / "fulltext" / "pdfs"
MANIFEST = ROOT / "matching" / "data" / "fulltext" / "manifest.jsonl"
OUT_CORPUS = Path(__file__).resolve().parent / "data" / "pdf_corpus.parquet"
OUT_MAP = Path(__file__).resolve().parent / "data" / "prereg_to_pdf.parquet"

N_CHUNKS = 8
CHUNK_CHARS = 1500
MAX_ABSTRACT_CHARS = 2500
MAX_SECTION_CHARS = 6000
SKIP_HEAD_CHARS = 1000  # skip title/authors at start


# Headers we look for at the *start* of a line (with optional numbering).
HEADER_PATTERN = (
    r"(?m)^[ \t]*(?:\d+\.?\d*\.?\s+)?"
    r"({names})"
    r"[ \t]*:?[ \t]*$"
)
ABSTRACT_RE = re.compile(
    HEADER_PATTERN.format(names="Abstract|ABSTRACT|Summary"),
)
RESULTS_RE = re.compile(
    HEADER_PATTERN.format(
        names=(
            r"Results?|Findings?|Main\s+Results?|Empirical\s+Results?"
            r"|Empirical\s+Findings?"
        )
    ),
    re.IGNORECASE,
)
NEXT_MAJOR_RE = re.compile(
    HEADER_PATTERN.format(
        names=(
            r"Introduction|Background|Method[s]?|Materials\s+and\s+Methods"
            r"|Data|Experimental\s+Design|Discussion|Conclusion[s]?"
            r"|References|Bibliography|Acknowledg(?:e)?ments"
            r"|Appendix"
        )
    ),
    re.IGNORECASE,
)


def _safe_text(pdf_path: Path) -> tuple[str, int]:
    """Return concatenated page text + page count; '' on failure."""
    import fitz  # PyMuPDF
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return "", 0
    try:
        n_pages = doc.page_count
        text = "\n".join(p.get_text() for p in doc)
        return text, n_pages
    finally:
        doc.close()


def _extract_abstract(text: str) -> str:
    """Pull the abstract: between Abstract heading and next major heading."""
    m = ABSTRACT_RE.search(text)
    if m:
        start = m.end()
        tail = text[start:start + MAX_ABSTRACT_CHARS + 1000]
        nm = NEXT_MAJOR_RE.search(tail)
        end = start + (nm.start() if nm else MAX_ABSTRACT_CHARS)
        return text[start:end].strip()
    # Fallback: first MAX_ABSTRACT_CHARS chars after a small head skip.
    return text[SKIP_HEAD_CHARS:SKIP_HEAD_CHARS + MAX_ABSTRACT_CHARS].strip()


def _extract_results(text: str) -> str:
    """Pull a results section if a 'Results' header exists on its own line."""
    m = RESULTS_RE.search(text)
    if not m:
        return ""
    start = m.end()
    tail = text[start:start + MAX_SECTION_CHARS + 2000]
    nm = NEXT_MAJOR_RE.search(tail)
    end = start + (nm.start() if nm else MAX_SECTION_CHARS)
    return text[start:end].strip()


def _make_chunks(text: str) -> list[str]:
    """Return N_CHUNKS evenly-spaced ~CHUNK_CHARS windows across the doc."""
    body = text[SKIP_HEAD_CHARS:]
    if len(body) < CHUNK_CHARS:
        return [body.strip()] if body.strip() else []
    step = max(1, (len(body) - CHUNK_CHARS) // max(1, N_CHUNKS - 1))
    chunks = []
    for i in range(N_CHUNKS):
        s = i * step
        chunks.append(body[s:s + CHUNK_CHARS].strip())
    # de-dupe (shorter docs end up repeating the tail chunk)
    seen = set()
    unique = []
    for c in chunks:
        if c and c[:200] not in seen:
            seen.add(c[:200])
            unique.append(c)
    return unique


def main() -> None:
    print(f"reading manifest from {MANIFEST}")
    refs: list[dict] = []
    pdf_present: set[str] = set()
    available_files = {p.name for p in PDF_DIR.glob("*.pdf")}
    print(f"  {len(available_files):,} PDFs on disk")

    work_ids = []
    with MANIFEST.open() as f:
        for line in f:
            r = json.loads(line)
            wid = r["work_id"]
            fname = f"{wid}.pdf"
            if fname not in available_files:
                continue
            pdf_present.add(wid)
            work_ids.append(wid)
            for ref in (r.get("prereg_refs") or []):
                refs.append({
                    "prereg_platform": ref["platform"],
                    "prereg_id": ref["prereg_id"],
                    "work_id": wid,
                    "match_method": ref.get("match_method"),
                    "match_score": ref.get("match_score"),
                })
    map_df = pd.DataFrame(refs).drop_duplicates()
    print(f"  manifest yields {len(map_df):,} (prereg, pdf) mappings "
          f"across {map_df['work_id'].nunique():,} unique works")

    OUT_MAP.parent.mkdir(parents=True, exist_ok=True)
    map_df.to_parquet(OUT_MAP, index=False)
    print(f"wrote {OUT_MAP}")

    print(f"\nparsing {len(pdf_present):,} PDFs (this can take a few "
          f"minutes)...")
    rows = []
    n_with_results = 0
    n_failed = 0
    for i, wid in enumerate(sorted(pdf_present), 1):
        if i % 100 == 0:
            print(f"  {i:,}/{len(pdf_present):,}")
        text, n_pages = _safe_text(PDF_DIR / f"{wid}.pdf")
        if not text:
            n_failed += 1
            continue
        abstract = _extract_abstract(text)
        results = _extract_results(text)
        if results:
            n_with_results += 1
        chunks = _make_chunks(text)
        rows.append({
            "work_id": wid,
            "n_pages": n_pages,
            "n_chars": len(text),
            "abstract": abstract[:MAX_ABSTRACT_CHARS],
            "results_section": results[:MAX_SECTION_CHARS],
            "n_chunks": len(chunks),
            "chunks": chunks,
        })

    df = pd.DataFrame(rows)
    df.to_parquet(OUT_CORPUS, index=False)
    print(f"\nwrote {len(df):,} rows to {OUT_CORPUS}")
    print(f"  {n_with_results:,} ({100*n_with_results/max(len(df),1):.1f}%) "
          f"have an identifiable Results section")
    print(f"  {n_failed:,} PDFs failed to parse")
    print(f"  median pages={df['n_pages'].median():.0f}, "
          f"median chars={df['n_chars'].median():.0f}")


if __name__ == "__main__":
    main()
