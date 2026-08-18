"""Track B: structured-only churn prediction on IBM Telco.

This is the control condition for the deck's central claim. Telco carries a
*real, observed* churn outcome but no customer text, so it establishes what a
conventional churn model achieves when it can only see what customers DO.
Track A shows what is achievable from what customers SAY.

The two tracks are different populations and are never merged or averaged; they
are reported side by side as separate evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .evaluate import best_f1_threshold, compute_metrics

DROP_COLS = ("customerID",)
TARGET = "Churn"


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Split into feature frame and binary target."""
    work = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = work.pop(TARGET).map({"Yes": 1, "No": 0}).to_numpy()
    if np.isnan(y).any():
        raise ValueError("Telco churn column contains values outside {Yes, No}")
    return work, y.astype(int)


def _preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric = x.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in x.columns if c not in numeric]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def run_track_b(df: pd.DataFrame, cfg, log=print) -> dict:
    """Train logistic regression + XGBoost on structured features only."""
    from .models import build_logreg, build_xgboost

    seed = int(cfg["project"]["random_seed"])
    x, y = prepare(df)

    x_tr, x_tmp, y_tr, y_tmp = train_test_split(
        x, y, test_size=float(cfg["split"]["test_size"]) + float(cfg["split"]["val_size"]),
        stratify=y, random_state=seed,
    )
    rel_test = float(cfg["split"]["test_size"]) / (
        float(cfg["split"]["test_size"]) + float(cfg["split"]["val_size"])
    )
    x_va, x_te, y_va, y_te = train_test_split(
        x_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed
    )

    results: dict[str, dict] = {}
    curves: dict[str, tuple] = {}
    for label, factory in (
        ("Telco LogReg (structured)", lambda: build_logreg(cfg)),
        ("Telco XGBoost (structured)", lambda: build_xgboost(cfg, y_tr)),
    ):
        pipe = Pipeline([("prep", _preprocessor(x)), ("clf", factory())])
        pipe.fit(x_tr, y_tr)
        p_va = pipe.predict_proba(x_va)[:, 1]
        p_te = pipe.predict_proba(x_te)[:, 1]
        thr = best_f1_threshold(y_va, p_va)
        results[label] = compute_metrics(y_te, p_te, thr)
        curves[label] = (y_te, p_te)
        log(f"    {label}: recall={results[label]['recall']:.3f} "
            f"f1={results[label]['f1']:.3f} roc_auc={results[label]['roc_auc']:.3f}")

    return {
        "results": results,
        "curves": curves,
        "n_customers": int(len(x)),
        "churn_rate": round(float(y.mean()), 4),
        "n_test": int(len(y_te)),
    }
