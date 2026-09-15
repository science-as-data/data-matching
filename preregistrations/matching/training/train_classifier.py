"""Stage 3: train a binary classifier on the feature matrix.

Models:
* Logistic Regression (baseline, calibrated)
* LightGBM (if available)

Cross-validation: GroupKFold on prereg_id so the same pre-reg never appears
in both train and test (avoids leakage on highly-correlated pair features
from the same query).

Outputs:
* models/classifier_<name>_<timestamp>.joblib  -- the fitted pipeline
* training/logs/train_<timestamp>.json        -- per-model metrics

Metrics reported per fold and overall:
* precision, recall, F1 at probability >= 0.5
* PR-AUC, ROC-AUC
* Per-platform precision/recall/F1 (so we can see if AsPredicted underperforms)
* Calibration: Brier score
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .heartbeat import log_event


FEATURES = [
    "title_sim",
    "author_overlap",
    "has_author_overlap",
    "year_ok",
    "identifier_hit",
    "year_diff",
    "year_diff_known",
    "has_doi",
    "abstract_semantic_sim",
    "is_aea",
    "is_aspredicted",
    "is_fulltext_method",
    "is_title_method",
    "match_score",  # original rule-based score is a useful prior
]


def load_features(path: Path):
    import pandas as pd
    if str(path).endswith(".jsonl"):
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_parquet(path)
    # Sanity-check columns.
    missing = [c for c in FEATURES + ["label", "prereg_id", "prereg_platform"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def evaluate(y_true, y_prob, platforms, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        precision_recall_fscore_support, roc_auc_score, average_precision_score,
        brier_score_loss,
    )
    y_pred = (y_prob >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    out = {
        "threshold": threshold,
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if y_true.sum() > 0 else None,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if y_true.sum() > 0 else None,
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }
    # Per-platform breakdown
    per_platform = {}
    for plat in set(platforms):
        mask = platforms == plat
        if mask.sum() == 0:
            continue
        yt = y_true[mask]; yp = y_pred[mask]; ypr = y_prob[mask]
        if yt.sum() == 0:
            per_platform[plat] = {"n": int(mask.sum()), "n_pos": 0,
                                  "note": "no positives in this split"}
            continue
        pp, rr, ff, _ = precision_recall_fscore_support(
            yt, yp, average="binary", zero_division=0)
        per_platform[plat] = {
            "n": int(mask.sum()), "n_pos": int(yt.sum()),
            "precision": round(float(pp), 4),
            "recall": round(float(rr), 4),
            "f1": round(float(ff), 4),
            "roc_auc": round(float(roc_auc_score(yt, ypr)), 4),
            "pr_auc": round(float(average_precision_score(yt, ypr)), 4),
        }
    out["per_platform"] = per_platform
    return out


def fit_logreg(X_train, y_train, sample_weight=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.calibration import CalibratedClassifierCV
    base = Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
    ])
    base.fit(X_train, y_train, lr__sample_weight=sample_weight)
    # Calibrate via Platt (sigmoid) on the same training data; for stronger
    # generalization a held-out calibration set would be better but our N is
    # small.
    cal = CalibratedClassifierCV(estimator=base, cv=3, method="sigmoid")
    cal.fit(X_train, y_train)
    return cal


def fit_lgbm(X_train, y_train, sample_weight=None):
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05,
        num_leaves=31, max_depth=-1,
        class_weight="balanced", random_state=42, verbose=-1,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model


def train(features_path: Path, out_dir: Path, log_dir: Path,
          upweight_aspredicted: float = 3.0,
          n_splits: int = 5,
          exclude_features: tuple[str, ...] = ()) -> dict:
    """If `exclude_features` is non-empty, those columns are dropped before
    training -- useful for honest evaluation when some features are derived
    from (or correlate too strongly with) the label-generating rule."""
    from sklearn.model_selection import GroupKFold

    log_path = log_dir / f"train_{_ts()}.log"
    log_event(log_path, "start", features=str(features_path),
              exclude_features=list(exclude_features))

    df = load_features(features_path)
    log_event(log_path, "loaded",
              n_rows=int(len(df)), n_pos=int(df["label"].sum()),
              n_preregs=int(df["prereg_id"].nunique()))

    active_features = [f for f in FEATURES if f not in exclude_features]

    # Build feature matrix.
    X = df[active_features].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int8)
    groups = df["prereg_id"].to_numpy()
    platforms = df["prereg_platform"].to_numpy()

    # Up-weight AsPredicted positives so the smaller cohort isn't dominated by AEA.
    sw = np.ones(len(df), dtype=np.float32)
    asp_pos_mask = (platforms == "aspredicted") & (y == 1)
    sw[asp_pos_mask] = upweight_aspredicted
    log_event(log_path, "weights",
              upweight_aspredicted=upweight_aspredicted,
              n_upweighted=int(asp_pos_mask.sum()))

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    for model_name, fit_fn in [("logreg", fit_logreg), ("lgbm", fit_lgbm)]:
        log_event(log_path, "fit_cv_start", model=model_name)
        cv = GroupKFold(n_splits=n_splits)
        fold_preds = np.zeros(len(df), dtype=np.float32)
        for i, (tr, te) in enumerate(cv.split(X, y, groups=groups)):
            try:
                model = fit_fn(X[tr], y[tr], sample_weight=sw[tr])
                fold_preds[te] = model.predict_proba(X[te])[:, 1]
                log_event(log_path, "fold_done", model=model_name, fold=i,
                          n_train=int(tr.size), n_test=int(te.size),
                          test_pos=int(y[te].sum()))
            except Exception as e:
                log_event(log_path, "fold_failed", model=model_name, fold=i, err=str(e))
                raise
        # Overall metrics on out-of-fold predictions.
        metrics = evaluate(y, fold_preds, platforms, threshold=0.5)
        results[model_name] = metrics
        log_event(log_path, "cv_done", model=model_name, **{k: v for k, v in metrics.items()
                                                            if k != "per_platform"})
        # Fit final model on all data and save.
        log_event(log_path, "fit_full", model=model_name)
        final_model = fit_fn(X, y, sample_weight=sw)
        import joblib
        out_path = out_dir / f"classifier_{model_name}_{_ts()}.joblib"
        joblib.dump({
            "model": final_model,
            "features": active_features,
            "trained_at": _ts(),
            "cv_metrics": metrics,
            "training_rows": int(len(df)),
            "training_positives": int(df["label"].sum()),
            "training_preregs": int(df["prereg_id"].nunique()),
            "excluded_features": list(exclude_features),
        }, out_path)
        results[model_name]["saved"] = str(out_path)
        log_event(log_path, "saved", model=model_name, path=str(out_path))

    summary = {
        "features": str(features_path),
        "n_rows": int(len(df)),
        "n_positives": int(y.sum()),
        "n_preregs": int(df["prereg_id"].nunique()),
        "results": results,
        "log": str(log_path),
    }

    summary_path = log_dir / f"train_summary_{_ts()}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("models"))
    ap.add_argument("--log-dir", type=Path, default=Path("training/logs"))
    ap.add_argument("--upweight-aspredicted", type=float, default=3.0)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--exclude-features", nargs="*", default=[],
                    help="Feature columns to drop before training (e.g. "
                         "match_score is_fulltext_method is_title_method)")
    args = ap.parse_args()
    s = train(args.features, args.out_dir, args.log_dir,
              upweight_aspredicted=args.upweight_aspredicted,
              n_splits=args.n_splits,
              exclude_features=tuple(args.exclude_features))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
