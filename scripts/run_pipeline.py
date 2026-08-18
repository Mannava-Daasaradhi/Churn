"""End-to-end pipeline: data -> features -> models -> evaluation -> artefacts.

Usage
-----
    python scripts/run_pipeline.py                # full run (both tracks)
    python scripts/run_pipeline.py --no-bert      # skip transformer stages
    python scripts/run_pipeline.py --track a      # text track only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config, resolve, set_seed  # noqa: E402
from src.data import (  # noqa: E402
    build_customer_dataset, feature_frame, label_report, load_telco, load_tweets,
)
from src.evaluate import (  # noqa: E402
    best_f1_threshold, compute_metrics, metrics_table, plot_confusion,
    plot_curves, plot_metric_comparison, threshold_for_recall,
)
from src.explain import (  # noqa: E402
    defection_marker_recall, error_analysis, error_pattern_stats, plot_top_terms,
    shap_top_features, top_coefficients,
)
from src.features import (  # noqa: E402
    build_embeddings, build_tfidf, build_tfidf_plus, top_topic_words,
)
from src.models import (  # noqa: E402
    build_logreg, build_xgboost, cross_val_probs, finetune_distilbert, fit_predict,
)
from src.preprocess import preprocess_frame  # noqa: E402
from src.telco import run_track_b  # noqa: E402

_T0 = time.time()


def log(msg: str = "") -> None:
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def make_splits(customers: pd.DataFrame, cfg) -> dict:
    """Stratified train/val/test split at the CUSTOMER level (no message leaks)."""
    seed = int(cfg["project"]["random_seed"])
    test_size = float(cfg["split"]["test_size"])
    val_size = float(cfg["split"]["val_size"])
    y = customers["churn_risk"]

    train, tmp = train_test_split(
        customers, test_size=test_size + val_size, stratify=y, random_state=seed
    )
    rel = test_size / (test_size + val_size)
    val, test = train_test_split(
        tmp, test_size=rel, stratify=tmp["churn_risk"], random_state=seed
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def run_track_a(cfg, use_bert: bool) -> dict:
    """Text track: churn risk predicted from what customers wrote."""
    figures = resolve(cfg["paths"]["figures_dir"])

    log("Track A | loading airline tweets")
    tweets = load_tweets(cfg)
    customers = build_customer_dataset(tweets, cfg)
    stats = label_report(customers)
    log(f"  customers={stats['n_customers']} churn_rate={stats['churn_rate']:.3f}")

    # Enforce the leakage guard: from here on, only model-safe columns exist.
    customers = feature_frame(customers)

    log("Track A | preprocessing text")
    customers = customers.rename(columns={"text": "raw_text"})
    customers = preprocess_frame(customers, cfg, text_col="raw_text", out_col="clean_text")
    log(f"  after cleaning/dedupe: {len(customers)} customers "
        f"(churn_rate={customers['churn_risk'].mean():.3f})")

    splits = make_splits(customers, cfg)
    for name, part in splits.items():
        log(f"  {name}: n={len(part)} churn={part['churn_risk'].mean():.3f}")

    y_tr = splits["train"]["churn_risk"].to_numpy()
    y_va = splits["val"]["churn_risk"].to_numpy()
    y_te = splits["test"]["churn_risk"].to_numpy()

    log("Track A | building TF-IDF (layer 1)")
    tfidf = build_tfidf(
        splits["train"]["clean_text"], splits["val"]["clean_text"],
        splits["test"]["clean_text"], cfg,
    )
    log(f"  tfidf dims: {tfidf.train.shape}")

    log("Track A | building TF-IDF + VADER + LDA (layer 2)")
    plus = build_tfidf_plus(tfidf, splits, cfg)
    log(f"  layer-2 dims: {plus.train.shape}")

    results: dict[str, dict] = {}
    curves: dict[str, tuple] = {}
    artefacts: dict = {}

    def evaluate(name: str, p_va, p_te) -> None:
        thr = best_f1_threshold(y_va, p_va)
        metrics = compute_metrics(y_te, p_te, thr)
        metrics["threshold_for_90_recall"] = threshold_for_recall(y_va, p_va, 0.90)
        metrics.update(
            {
                "precision_at_90_recall": compute_metrics(
                    y_te, p_te, metrics["threshold_for_90_recall"]
                )["precision"]
            }
        )
        results[name] = metrics
        curves[name] = (y_te, p_te)
        log(f"  {name}: recall={metrics['recall']:.3f} precision={metrics['precision']:.3f} "
            f"f1={metrics['f1']:.3f} roc_auc={metrics['roc_auc']:.3f} pr_auc={metrics['pr_auc']:.3f}")

    # ---- Layer 1: logistic regression on TF-IDF -------------------------- #
    log("Track A | model: LogReg + TF-IDF")
    lr1, p_va, p_te = fit_predict(build_logreg(cfg), tfidf.train, y_tr, tfidf.val, tfidf.test)
    evaluate("LogReg + TF-IDF", p_va, p_te)
    coef_df = top_coefficients(lr1, tfidf.feature_names, n=20)
    coef_df.to_csv(resolve(cfg["paths"]["reports_dir"]) / "top_terms_logreg.csv", index=False)
    plot_top_terms(coef_df, figures / "top_terms_logreg.png",
                   "Top churn-signal terms (LogReg + TF-IDF)")
    artefacts["top_terms_logreg"] = coef_df

    # ---- Layer 2: logistic regression + XGBoost -------------------------- #
    log("Track A | model: LogReg + TF-IDF+Sentiment+LDA")
    _, p_va, p_te = fit_predict(build_logreg(cfg), plus.train, y_tr, plus.val, plus.test)
    evaluate("LogReg + TF-IDF+Sent+LDA", p_va, p_te)

    log("Track A | model: XGBoost + TF-IDF+Sentiment+LDA")
    xgb, p_va, p_te = fit_predict(build_xgboost(cfg, y_tr), plus.train, y_tr, plus.val, plus.test)
    evaluate("XGBoost + TF-IDF+Sent+LDA", p_va, p_te)
    xgb_probs_te = p_te
    xgb_thr = results["XGBoost + TF-IDF+Sent+LDA"]["threshold"]

    log("Track A | SHAP on XGBoost")
    try:
        sample = plus.test[: min(400, plus.test.shape[0])]
        shap_df = shap_top_features(xgb, sample, plus.feature_names, n=20)
        shap_df.to_csv(resolve(cfg["paths"]["reports_dir"]) / "top_terms_shap.csv", index=False)
        plot_top_terms(shap_df, figures / "top_terms_shap.png",
                       "Top churn drivers by mean |SHAP| (XGBoost)")
        artefacts["top_terms_shap"] = shap_df
    except Exception as exc:  # SHAP is optional, never fail the run for it
        log(f"  SHAP skipped: {type(exc).__name__}: {exc}")

    # ---- LDA topics ------------------------------------------------------ #
    topics = top_topic_words(plus.extras["lda"], plus.extras["counts"], n_words=8)
    artefacts["topics"] = topics
    log(f"  LDA topics: {len(topics)}")

    # ---- Layer 3: transformer ------------------------------------------- #
    if use_bert:
        log("Track A | building DistilBERT embeddings (layer 3)")
        emb = build_embeddings(splits, cfg)
        log(f"  embedding dims: {emb.train.shape}")
        log("Track A | model: LogReg + BERT embeddings")
        _, p_va, p_te = fit_predict(build_logreg(cfg), emb.train, y_tr, emb.val, emb.test)
        evaluate("LogReg + BERT embeddings", p_va, p_te)

        log("Track A | model: DistilBERT fine-tuned")
        _, _, p_va, p_te = finetune_distilbert(splits, cfg, log=log)
        evaluate("DistilBERT (fine-tuned)", p_va, p_te)
    else:
        log("Track A | BERT stages skipped (--no-bert)")

    # ---- Cross-validation discipline ------------------------------------- #
    log("Track A | 5-fold CV (LogReg + TF-IDF, train+val)")
    from scipy import sparse

    x_cv = sparse.vstack([tfidf.train, tfidf.val], format="csr")
    y_cv = np.concatenate([y_tr, y_va])
    cv_probs = cross_val_probs(build_logreg(cfg), x_cv, y_cv, cfg)
    cv_metrics = compute_metrics(y_cv, cv_probs, 0.5)
    log(f"  CV recall={cv_metrics['recall']:.3f} f1={cv_metrics['f1']:.3f} "
        f"roc_auc={cv_metrics['roc_auc']:.3f}")

    # ---- Diagnostics ------------------------------------------------------ #
    best_name = max(results, key=lambda k: results[k]["recall"])
    log(f"Track A | best by recall: {best_name}")
    plot_curves(curves, figures, tag="_track_a")
    table = metrics_table(results)
    plot_metric_comparison(table, figures / "model_comparison.png")
    plot_confusion(y_te, xgb_probs_te, xgb_thr,
                   "XGBoost + TF-IDF+Sent+LDA (test)",
                   figures / "confusion_xgboost.png")

    errors = error_analysis(splits["test"]["raw_text"], y_te, xgb_probs_te, xgb_thr, n=10)
    marker = defection_marker_recall(splits["test"]["raw_text"], y_te, xgb_probs_te, xgb_thr)
    log(f"  defection-marker check: {marker}")
    patterns = error_pattern_stats(splits["test"]["raw_text"], y_te, xgb_probs_te, xgb_thr)
    log(f"  FN vader={patterns['missed_churners'].get('mean_vader_compound')} "
        f"FP vader={patterns['false_alarms'].get('mean_vader_compound')}")

    return {
        "results": results,
        "curves": curves,
        "table": table,
        "label_stats": stats,
        "n_after_clean": int(len(customers)),
        "churn_rate_after_clean": round(float(customers["churn_risk"].mean()), 4),
        "splits_sizes": {k: int(len(v)) for k, v in splits.items()},
        "cv_metrics": cv_metrics,
        "artefacts": artefacts,
        "errors": errors,
        "defection_marker": marker,
        "error_patterns": patterns,
        "tfidf_dims": list(tfidf.train.shape),
        "layer2_dims": list(plus.train.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Churn-from-text pipeline")
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-bert", action="store_true", help="skip transformer stages")
    parser.add_argument("--track", choices=["a", "b", "both"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["project"]["random_seed"]))
    reports = resolve(cfg["paths"]["reports_dir"])

    payload: dict = {}
    if args.track in ("a", "both"):
        track_a = run_track_a(cfg, use_bert=not args.no_bert)
        payload["track_a"] = track_a
        track_a["table"].to_csv(reports / "results_track_a.csv", index=False)
        for name, frame in track_a["errors"].items():
            frame.to_csv(reports / f"errors_{name}.csv", index=False)

    if args.track in ("b", "both"):
        log("Track B | Telco structured baseline")
        track_b = run_track_b(load_telco(cfg), cfg, log=log)
        payload["track_b"] = track_b
        metrics_table(track_b["results"]).to_csv(reports / "results_track_b.csv", index=False)
        plot_curves(track_b["curves"], resolve(cfg["paths"]["figures_dir"]), tag="_track_b")

    # JSON summary consumed by the report and deck builders.
    serialisable = {
        "track_a": {
            k: v for k, v in payload.get("track_a", {}).items()
            if k not in ("curves", "table", "artefacts", "errors")
        },
        "track_b": {
            k: v for k, v in payload.get("track_b", {}).items() if k != "curves"
        },
    }
    if "track_a" in payload:
        serialisable["track_a"]["topics"] = payload["track_a"]["artefacts"].get("topics", [])
        for key in ("top_terms_logreg", "top_terms_shap"):
            frame = payload["track_a"]["artefacts"].get(key)
            if frame is not None:
                serialisable["track_a"][key] = frame.to_dict(orient="records")
        serialisable["track_a"]["errors"] = {
            k: v.to_dict(orient="records") for k, v in payload["track_a"]["errors"].items()
        }

    out = reports / "results.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(serialisable, handle, indent=2, default=float)
    log(f"Wrote {out}")
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
