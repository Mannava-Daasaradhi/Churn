"""Explainability: which words and topics actually drive churn risk.

The deck promises "a ranked list of churn-signal phrases a retention team could
act on". That is produced two ways and cross-checked:

* logistic-regression coefficients (global, signed, exactly interpretable)
* SHAP values on the XGBoost model (accounts for non-linear interactions)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _pretty(term: str) -> str:
    """Render internal negation tokens readably: ``neg_happy`` -> ``NOT happy``."""
    return " ".join(
        f"NOT {t[4:]}" if t.startswith("neg_") else t for t in term.split()
    )


def top_coefficients(model, feature_names, n: int = 20) -> pd.DataFrame:
    """Most churn-predictive and most retention-predictive terms."""
    coefs = np.asarray(model.coef_).ravel()
    names = np.asarray(feature_names)
    if len(coefs) != len(names):
        raise ValueError(f"coef/name length mismatch: {len(coefs)} vs {len(names)}")

    order = np.argsort(coefs)
    rows = []
    for idx in order[::-1][:n]:
        rows.append({"term": _pretty(names[idx]), "weight": float(coefs[idx]),
                     "direction": "churn"})
    for idx in order[:n]:
        rows.append({"term": _pretty(names[idx]), "weight": float(coefs[idx]),
                     "direction": "retain"})
    return pd.DataFrame(rows)


def shap_top_features(model, x_sample, feature_names, n: int = 20) -> pd.DataFrame:
    """Rank features by mean |SHAP| and label the direction of their effect.

    Direction is the sign of corr(feature value, SHAP value), not the sign of the
    mean SHAP value. A strong feature pushes some customers toward churn and
    others away, so its mean SHAP is near zero even when its influence is large;
    the correlation says whether a *high* value of the feature raises churn risk,
    which is the interpretation a beeswarm plot conveys.
    """
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x_sample)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]

    dense = x_sample.toarray() if hasattr(x_sample, "toarray") else np.asarray(x_sample)
    magnitude = np.abs(values).mean(axis=0)
    names = np.asarray(feature_names)
    idx = np.argsort(magnitude)[::-1][:n]

    effects = []
    for i in idx:
        col, shap_col = dense[:, i], values[:, i]
        # A constant feature in this sample has no observable direction.
        if col.std() < 1e-12 or shap_col.std() < 1e-12:
            effects.append(0.0)
        else:
            effects.append(float(np.corrcoef(col, shap_col)[0, 1]))
    effects = np.asarray(effects)

    return pd.DataFrame(
        {
            "term": [_pretty(names[i]) for i in idx],
            "mean_abs_shap": magnitude[idx],
            "value_shap_corr": effects,
            "direction": np.where(effects >= 0, "churn", "retain"),
        }
    )


def plot_top_terms(df: pd.DataFrame, out_path: Path, title: str, n: int = 20) -> None:
    """Horizontal bar chart of the strongest churn-signal phrases."""
    plt = _mpl()
    churn = df[df["direction"] == "churn"].head(n).iloc[::-1]
    if churn.empty:
        return
    col = "mean_abs_shap" if "mean_abs_shap" in churn.columns else "weight"
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(churn) + 1.4))
    ax.barh(churn["term"], churn[col], color="#c0392b")
    ax.set_xlabel(col.replace("_", " "))
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def error_analysis(
    texts: pd.Series, y_true, y_prob, threshold: float, n: int = 10
) -> dict[str, pd.DataFrame]:
    """Most confident mistakes in each direction - the deck's error analysis."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    frame = pd.DataFrame(
        {
            "text": texts.to_numpy(),
            "actual": y_true,
            "prob": y_prob,
            "pred": y_pred,
        }
    )
    missed = frame[(frame.actual == 1) & (frame.pred == 0)].nsmallest(n, "prob")
    false_alarm = frame[(frame.actual == 0) & (frame.pred == 1)].nlargest(n, "prob")
    return {"missed_churners": missed, "false_alarms": false_alarm}


def error_pattern_stats(texts: pd.Series, y_true, y_prob, threshold: float) -> dict:
    """Quantify *how* false negatives and false positives differ from the norm.

    Reported in the write-up instead of impressionistic claims about the errors:
    length, message count and VADER polarity for each error class.
    """
    from .features import sentiment_features

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    sent = sentiment_features(texts)
    frame = pd.DataFrame(
        {
            "len": texts.str.len().to_numpy(),
            # Messages were joined with a newline separator when aggregating.
            "n_msgs": texts.str.count("\n").to_numpy() + 1,
            "vader": sent["vader_compound"].to_numpy(),
            "actual": y_true,
            "pred": y_pred,
        }
    )

    def summarise(mask) -> dict:
        sub = frame[mask]
        if sub.empty:
            return {}
        return {
            "n": int(len(sub)),
            "median_chars": float(sub["len"].median()),
            "pct_multi_message": round(float((sub["n_msgs"] > 1).mean()), 4),
            "mean_vader_compound": round(float(sub["vader"].mean()), 4),
        }

    return {
        "all_test": summarise(frame.index == frame.index),
        "true_churn": summarise(frame.actual == 1),
        "missed_churners": summarise((frame.actual == 1) & (frame.pred == 0)),
        "false_alarms": summarise((frame.actual == 0) & (frame.pred == 1)),
    }


def defection_marker_recall(texts: pd.Series, y_true, y_prob, threshold: float) -> dict:
    """Does the model catch customers who say outright that they are leaving?

    These phrases were never used to build the label, so this is an honest check
    that the model learned real defection language rather than label artefacts.
    """
    from .features import DEFECTION_MARKERS

    lowered = texts.str.lower()
    has_marker = lowered.apply(lambda t: any(m in t for m in DEFECTION_MARKERS))
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    subset = has_marker.to_numpy()
    n = int(subset.sum())
    if n == 0:
        return {"n_customers_with_marker": 0}
    return {
        "n_customers_with_marker": n,
        "pct_of_test": round(float(subset.mean()), 4),
        "actual_churn_rate_in_group": round(float(y_true[subset].mean()), 4),
        "model_flag_rate_in_group": round(float(y_pred[subset].mean()), 4),
        "recall_in_group": round(
            float((y_pred[subset & (y_true == 1)] == 1).mean())
            if int((subset & (y_true == 1)).sum()) else float("nan"),
            4,
        ),
    }
