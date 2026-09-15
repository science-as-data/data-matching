"""Stage 1: build labeled (pre-reg, candidate) pairs from match-batch JSONL.

Output one JSONL row per pair with shape:
    {prereg_platform, prereg_id, source, source_paper_id, label, ...}

Label rules:
  - 1 (positive):
      * AEA RCT  : match_method == 'identifier_fulltext_aea_rct' AND score >= 0.95
      * AsPredicted: match_method in {'title_author','title_year'} AND score >= 0.95
  - 0 (negative):
      * any other candidate row from a pre-reg that has at least one positive
        (so the negative pool is anchored to pre-regs we know are matchable;
         removes the "unidentified positive" contamination risk of pre-regs
         with no known positive)
  - dropped: candidates from pre-regs without any positive (treated as unknown,
             since we cannot tell if their pool contains an unidentified positive)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from .heartbeat import log_event


POSITIVE_THRESHOLD = 0.95

# (platform -> set of methods that count as a "positive" at >= threshold)
POSITIVE_METHODS = {
    "aea-rct": {"identifier_fulltext_aea_rct"},
    "aspredicted": {"title_author", "title_year"},
}


def iter_candidates(jsonl_paths: list[Path]) -> Iterator[dict]:
    for p in jsonl_paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def build_labels(
    aea_paths: list[Path],
    asp_paths: list[Path],
    out_path: Path,
    log_path: Path,
) -> dict:
    log_event(log_path, "start", inputs={
        "aea": [str(p) for p in aea_paths],
        "asp": [str(p) for p in asp_paths],
    }, out=str(out_path), positive_threshold=POSITIVE_THRESHOLD)

    # Pass 1: identify pre-regs with at least one positive.
    positives_by_prereg: dict[tuple[str, str], list[dict]] = defaultdict(list)
    n_rows = 0
    for rec in iter_candidates(aea_paths + asp_paths):
        n_rows += 1
        platform = rec["prereg_platform"]
        method = rec.get("match_method", "")
        score = float(rec.get("match_score", 0.0))
        if method in POSITIVE_METHODS.get(platform, set()) and score >= POSITIVE_THRESHOLD:
            key = (platform, rec["prereg_id"])
            positives_by_prereg[key].append(rec)
    log_event(log_path, "pass1_done",
              total_input_rows=n_rows,
              preregs_with_positive=len(positives_by_prereg))

    # Per-prereg: take ONE positive (best by score), keep all other candidates as negatives.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    label_counts: Counter = Counter()
    platform_counts: Counter = Counter()
    method_counts: Counter = Counter()
    out_path.unlink(missing_ok=True)

    # Pass 2: stream all rows, emit labeled pairs only for pre-regs with positives.
    by_prereg_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in iter_candidates(aea_paths + asp_paths):
        key = (rec["prereg_platform"], rec["prereg_id"])
        if key in positives_by_prereg:
            by_prereg_rows[key].append(rec)

    with out_path.open("w", encoding="utf-8") as out_f:
        for (platform, prereg_id), rows in by_prereg_rows.items():
            # Best positive for this prereg.
            pos_rows = [r for r in rows
                        if r.get("match_method", "") in POSITIVE_METHODS.get(platform, set())
                        and float(r.get("match_score", 0.0)) >= POSITIVE_THRESHOLD]
            best_pos = max(pos_rows, key=lambda r: float(r.get("match_score", 0.0)))
            best_pos_key = (best_pos["source"], best_pos["source_paper_id"])

            for r in rows:
                k = (r["source"], r["source_paper_id"])
                # Same source_paper_id as the chosen positive is the positive.
                # (Other rows that resolve to the same paper via clustering are
                # excluded as "ambiguous"; they could be either positive or
                # within-source-collapse leftovers. v1 is strict: only the
                # exact positive row is label=1.)
                if k == best_pos_key:
                    label = 1
                else:
                    # Treat as negative unless it is itself a high-confidence
                    # positive method+score on the same prereg (rare but
                    # possible if multiple distinct papers match the rule).
                    is_pos = (r.get("match_method", "") in POSITIVE_METHODS.get(platform, set())
                              and float(r.get("match_score", 0.0)) >= POSITIVE_THRESHOLD)
                    if is_pos:
                        # multiple positives for same prereg; keep only the best,
                        # discard the others as "ambiguous"
                        continue
                    label = 0
                out_f.write(json.dumps({
                    "prereg_platform": platform,
                    "prereg_id": prereg_id,
                    "source": r["source"],
                    "source_paper_id": r["source_paper_id"],
                    "label": label,
                    "match_method": r.get("match_method"),
                    "match_score": r.get("match_score"),
                    "score_components": r.get("score_components") or {},
                    "doi": r.get("doi"),
                    "title": r.get("title"),
                    "authors": r.get("authors") or [],
                    "publication_year": r.get("publication_year"),
                    "cluster_key": r.get("cluster_key"),
                }) + "\n")
                label_counts[label] += 1
                platform_counts[(platform, label)] += 1
                method_counts[(r.get("match_method"), label)] += 1

    summary = {
        "input_rows": n_rows,
        "preregs_with_positive": len(positives_by_prereg),
        "labeled_pairs": sum(label_counts.values()),
        "label_counts": dict(label_counts),
        "per_platform": {f"{p}:{l}": c for (p, l), c in platform_counts.items()},
        "per_method": {f"{m}:{l}": c for (m, l), c in method_counts.items()},
        "output": str(out_path),
    }
    log_event(log_path, "done", **summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aea", nargs="+", required=True, type=Path,
                    help="AEA RCT match-batch candidate JSONL file(s)")
    ap.add_argument("--asp", nargs="+", required=True, type=Path,
                    help="AsPredicted match-batch candidate JSONL file(s)")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output JSONL path for labeled pairs")
    ap.add_argument("--log", type=Path, default=Path("training/logs/build_labels.log"))
    args = ap.parse_args()

    summary = build_labels(args.aea, args.asp, args.out, args.log)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
