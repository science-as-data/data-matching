"""Stage 5: human-readable evaluation report from a trained model + features.

Re-runs the same GroupKFold predictions, then writes:
* eval_report.md  -- summary metrics, per-platform breakdown, threshold sweep
* per_prereg_best_match.csv -- top-1 candidate by predicted probability per prereg

No new model fitting; uses the model saved by train_classifier.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.train_classifier import FEATURES, load_features


def report(
    features_path: Path, model_path: Path, out_dir: Path,
) -> dict:
    import joblib
    from sklearn.metrics import (
        precision_recall_fscore_support, roc_auc_score, average_precision_score,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(model_path)
    model = bundle["model"]
    assert bundle["features"] == FEATURES

    df = load_features(features_path)
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int8)
    platforms = df["prereg_platform"].to_numpy()
    probs = model.predict_proba(X)[:, 1]
    df = df.assign(match_probability=probs)

    # Threshold sweep
    sweep = []
    for t in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        yp = (probs >= t).astype(int)
        p, r, f, _ = precision_recall_fscore_support(y, yp, average="binary", zero_division=0)
        sweep.append((t, float(p), float(r), float(f), int(yp.sum())))

    # Per-platform metrics at default 0.5
    per_plat = {}
    for plat in sorted(set(platforms)):
        m = platforms == plat
        if y[m].sum() == 0:
            continue
        p, r, f, _ = precision_recall_fscore_support(
            y[m], (probs[m] >= 0.5).astype(int), average="binary", zero_division=0)
        per_plat[plat] = {
            "n": int(m.sum()), "n_pos": int(y[m].sum()),
            "precision": float(p), "recall": float(r), "f1": float(f),
            "roc_auc": float(roc_auc_score(y[m], probs[m])),
            "pr_auc": float(average_precision_score(y[m], probs[m])),
        }

    # Top-1 prediction per prereg
    df_sorted = df.sort_values(["prereg_id", "match_probability"], ascending=[True, False])
    top1 = df_sorted.groupby("prereg_id").head(1)
    top1_correct = int(((top1["label"] == 1)).sum())
    top1_total = int(len(top1))

    # Write report
    rpt = ["# Classifier Evaluation Report\n",
           f"- Model: `{model_path.name}`",
           f"- Trained at: {bundle.get('trained_at')}",
           f"- Features: {len(FEATURES)} (`{', '.join(FEATURES)}`)",
           f"- Eval rows: {len(df):,}  ({int(y.sum()):,} positives, "
           f"{int(len(df) - y.sum()):,} negatives)",
           "",
           "## Threshold sweep",
           "| Thresh | Precision | Recall | F1 | N predicted=1 |",
           "|---|---|---|---|---|"]
    for t, p, r, f1, n in sweep:
        rpt.append(f"| {t:.2f} | {p:.3f} | {r:.3f} | {f1:.3f} | {n:,} |")

    rpt += ["", "## Per-platform (threshold 0.5)",
            "| Platform | N pairs | N pos | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
            "|---|---|---|---|---|---|---|---|"]
    for plat, m in per_plat.items():
        rpt.append(f"| {plat} | {m['n']:,} | {m['n_pos']:,} | "
                   f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                   f"{m['roc_auc']:.3f} | {m['pr_auc']:.3f} |")

    rpt += ["", "## Top-1 per pre-reg",
            f"Of {top1_total:,} pre-regs, the top-1-by-probability candidate is the "
            f"gold positive in **{top1_correct:,}** ({100*top1_correct/top1_total:.1f}%).",
            "",
            "Cf. the CV metrics in the saved bundle; the gap between"
            " in-sample (this report) and CV gives a rough overfitting estimate."]

    report_path = out_dir / "eval_report.md"
    report_path.write_text("\n".join(rpt))

    # Top-1 CSV for inspection
    top1_csv = out_dir / "per_prereg_best_match.csv"
    top1[["prereg_platform", "prereg_id", "source_paper_id", "match_method",
          "match_score", "match_probability", "label"]].to_csv(top1_csv, index=False)

    return {
        "report": str(report_path),
        "top1_csv": str(top1_csv),
        "rows": int(len(df)),
        "top1_correct": top1_correct,
        "top1_total": top1_total,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("training/reports"))
    args = ap.parse_args()
    s = report(args.features, args.model, args.out_dir)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
