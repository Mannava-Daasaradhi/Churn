"""Dataset loading and construction of the customer-level churn-risk label.

Track A (text)  : Twitter US Airline Sentiment -> customer-level churn-risk proxy.
Track B (tabular): IBM Telco Customer Churn   -> real, observed churn label.

LEAKAGE DISCIPLINE
------------------
The Track A label is derived from CrowdFlower's human annotations
(``airline_sentiment``, ``negativereason``). Those annotation columns are the
*label source* and must never reach a model as a feature. :func:`build_customer_dataset`
therefore returns only ``customer_id``/``text``/``churn_risk`` plus audit columns
that are explicitly dropped by :func:`feature_frame`.
"""
from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

from .config import Config, resolve

# Columns that encode the label; never usable as model input.
LABEL_SOURCE_COLUMNS = (
    "airline_sentiment",
    "airline_sentiment_confidence",
    "negativereason",
    "negativereason_confidence",
    "airline_sentiment_gold",
    "negativereason_gold",
)

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120 Safari/537.36"}


def download_if_missing(url: str, dest: str | Path) -> Path:
    """Fetch ``url`` to ``dest`` unless it already exists."""
    path = resolve(dest)
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    request = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(request, context=ctx, timeout=180) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"Empty download from {url}")
    path.write_bytes(payload)
    return path


def load_tweets(cfg: Config) -> pd.DataFrame:
    """Load the raw airline tweets, downloading them on first run."""
    path = download_if_missing(cfg["data"]["tweets_url"], cfg["data"]["tweets_csv"])
    df = pd.read_csv(path)
    required = {"name", "text", "airline_sentiment", "negativereason", "airline"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Tweets CSV missing required columns: {sorted(missing)}")
    return df


def load_telco(cfg: Config) -> pd.DataFrame:
    """Load the IBM Telco churn dataset, downloading it on first run."""
    path = download_if_missing(cfg["data"]["telco_url"], cfg["data"]["telco_csv"])
    df = pd.read_csv(path)
    if "Churn" not in df.columns:
        raise ValueError("Telco CSV missing required 'Churn' column")
    # TotalCharges ships as text with blanks for tenure-0 customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def build_customer_dataset(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Aggregate tweets to one row per customer and attach the churn-risk label.

    A customer is ``churn_risk = 1`` iff **every** message they sent carries a
    negative sentiment annotation *and* at least one message is attributed to a
    retention-critical service failure. See ``docs/LABEL_DEFINITION.md``.
    """
    label_cfg = cfg["label"]
    min_conf = float(label_cfg["min_sentiment_confidence"])
    critical = set(label_cfg["retention_critical_reasons"])

    work = df.copy()
    work["text"] = work["text"].astype(str)

    # Boundary check: drop annotations we cannot trust rather than mislabel.
    work = work[work["airline_sentiment_confidence"].fillna(0) >= min_conf]

    work["is_negative"] = work["airline_sentiment"].eq("negative")
    work["is_critical"] = work["negativereason"].isin(critical) & work["is_negative"]

    grouped = work.groupby("name", sort=False)
    customers = pd.DataFrame(
        {
            "customer_id": grouped.size().index,
            "n_messages": grouped.size().to_numpy(),
            "n_negative": grouped["is_negative"].sum().to_numpy(),
            "n_critical": grouped["is_critical"].sum().to_numpy(),
            "airline": grouped["airline"].agg(lambda s: s.mode().iat[0]).to_numpy(),
            "text": grouped["text"].agg(" \n ".join).to_numpy(),
        }
    )

    customers["all_negative"] = customers["n_negative"] == customers["n_messages"]
    customers["has_critical"] = customers["n_critical"] > 0
    customers["churn_risk"] = (
        customers["all_negative"] & customers["has_critical"]
    ).astype(int)

    return customers.reset_index(drop=True)


def feature_frame(customers: pd.DataFrame) -> pd.DataFrame:
    """Strip every label-source/audit column, leaving only model-safe inputs."""
    audit = [
        "n_messages",
        "n_negative",
        "n_critical",
        "all_negative",
        "has_critical",
        *LABEL_SOURCE_COLUMNS,
    ]
    keep = [c for c in customers.columns if c not in audit]
    return customers[keep].copy()


def label_report(customers: pd.DataFrame) -> dict:
    """Summary statistics describing the constructed label."""
    n = len(customers)
    positives = int(customers["churn_risk"].sum())
    return {
        "n_customers": n,
        "n_churn_risk": positives,
        "churn_rate": round(positives / n, 4) if n else 0.0,
        "n_messages_total": int(customers["n_messages"].sum()),
        "mean_messages_per_customer": round(float(customers["n_messages"].mean()), 3),
        "pct_multi_message": round(float((customers["n_messages"] > 1).mean()), 4),
    }
