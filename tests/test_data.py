"""Tests for label construction and leakage discipline."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data import (  # noqa: E402
    LABEL_SOURCE_COLUMNS, build_customer_dataset, feature_frame, label_report,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _tweet(name, sentiment, reason, text="hello", conf=1.0, airline="United"):
    return {
        "name": name,
        "airline_sentiment": sentiment,
        "airline_sentiment_confidence": conf,
        "negativereason": reason,
        "airline": airline,
        "text": text,
    }


@pytest.fixture
def sample():
    return pd.DataFrame(
        [
            # all-negative + retention-critical -> churn_risk 1
            _tweet("alice", "negative", "Lost Luggage", "where are my bags"),
            _tweet("alice", "negative", "Late Flight", "still waiting"),
            # all-negative but only an irritant reason -> 0
            _tweet("bob", "negative", "Bad Flight", "seat was small"),
            # mixed sentiment, has a critical reason -> 0 (not ALL negative)
            _tweet("carol", "negative", "Cancelled Flight", "flight cancelled"),
            _tweet("carol", "positive", None, "thanks for rebooking"),
            # purely positive -> 0
            _tweet("dave", "positive", None, "great crew"),
            # low confidence -> dropped entirely
            _tweet("erin", "negative", "Lost Luggage", "lost bag", conf=0.2),
        ]
    )


class TestLabelConstruction:
    def test_all_negative_plus_critical_is_churn(self, sample, cfg):
        out = build_customer_dataset(sample, cfg)
        assert out.set_index("customer_id").loc["alice", "churn_risk"] == 1

    def test_irritant_reason_alone_is_not_churn(self, sample, cfg):
        out = build_customer_dataset(sample, cfg)
        assert out.set_index("customer_id").loc["bob", "churn_risk"] == 0

    def test_mixed_sentiment_is_not_churn(self, sample, cfg):
        """Requirement (a) is that EVERY message is negative."""
        out = build_customer_dataset(sample, cfg)
        assert out.set_index("customer_id").loc["carol", "churn_risk"] == 0

    def test_positive_customer_is_not_churn(self, sample, cfg):
        out = build_customer_dataset(sample, cfg)
        assert out.set_index("customer_id").loc["dave", "churn_risk"] == 0

    def test_low_confidence_annotations_are_dropped(self, sample, cfg):
        out = build_customer_dataset(sample, cfg)
        assert "erin" not in set(out["customer_id"])

    def test_one_row_per_customer(self, sample, cfg):
        out = build_customer_dataset(sample, cfg)
        assert out["customer_id"].is_unique

    def test_messages_are_aggregated(self, sample, cfg):
        out = build_customer_dataset(sample, cfg).set_index("customer_id")
        assert out.loc["alice", "n_messages"] == 2
        assert "bags" in out.loc["alice", "text"]
        assert "waiting" in out.loc["alice", "text"]


class TestLeakageDiscipline:
    def test_feature_frame_excludes_every_label_source_column(self, sample, cfg):
        frame = feature_frame(build_customer_dataset(sample, cfg))
        for col in LABEL_SOURCE_COLUMNS:
            assert col not in frame.columns

    def test_feature_frame_excludes_label_derived_counts(self, sample, cfg):
        frame = feature_frame(build_customer_dataset(sample, cfg))
        for col in ("n_negative", "n_critical", "all_negative", "has_critical"):
            assert col not in frame.columns

    def test_feature_frame_keeps_text_and_target(self, sample, cfg):
        frame = feature_frame(build_customer_dataset(sample, cfg))
        assert {"text", "churn_risk", "customer_id"} <= set(frame.columns)


class TestLabelReport:
    def test_reports_consistent_counts(self, sample, cfg):
        out = build_customer_dataset(sample, cfg)
        rep = label_report(out)
        assert rep["n_customers"] == len(out)
        assert rep["n_churn_risk"] == int(out["churn_risk"].sum())
        assert 0.0 <= rep["churn_rate"] <= 1.0
