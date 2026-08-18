"""Tests for metrics, threshold selection and feature builders."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.evaluate import (  # noqa: E402
    best_f1_threshold, compute_metrics, metrics_table, threshold_for_recall,
)
from src.features import build_tfidf, sentiment_features  # noqa: E402


class TestComputeMetrics:
    def test_perfect_prediction(self):
        m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.95], 0.5)
        assert m["recall"] == 1.0
        assert m["precision"] == 1.0
        assert m["f1"] == 1.0
        assert m["fn"] == 0 and m["fp"] == 0

    def test_confusion_counts_sum_to_n(self):
        y = [0, 1, 0, 1, 1, 0]
        p = [0.2, 0.8, 0.6, 0.3, 0.9, 0.1]
        m = compute_metrics(y, p, 0.5)
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == len(y)

    def test_all_negative_prediction_gives_zero_recall(self):
        m = compute_metrics([0, 1, 1], [0.1, 0.2, 0.3], 0.9)
        assert m["recall"] == 0.0
        assert m["f1"] == 0.0

    def test_threshold_is_recorded(self):
        assert compute_metrics([0, 1], [0.1, 0.9], 0.42)["threshold"] == 0.42

    def test_lower_threshold_never_reduces_recall(self):
        y = np.random.RandomState(0).randint(0, 2, 200)
        p = np.random.RandomState(1).rand(200)
        high = compute_metrics(y, p, 0.8)["recall"]
        low = compute_metrics(y, p, 0.2)["recall"]
        assert low >= high


class TestThresholds:
    def test_best_f1_threshold_in_unit_interval(self):
        rng = np.random.RandomState(0)
        y = rng.randint(0, 2, 300)
        p = rng.rand(300)
        assert 0.0 <= best_f1_threshold(y, p) <= 1.0

    def test_threshold_for_recall_achieves_target(self):
        rng = np.random.RandomState(3)
        y = rng.randint(0, 2, 400)
        # Correlated scores so a meaningful threshold exists.
        p = np.clip(y * 0.5 + rng.rand(400) * 0.5, 0, 1)
        thr = threshold_for_recall(y, p, 0.90)
        assert compute_metrics(y, p, thr)["recall"] >= 0.90


class TestMetricsTable:
    def test_sorted_by_recall_descending(self):
        results = {
            "a": compute_metrics([0, 1, 1], [0.1, 0.9, 0.8], 0.5),
            "b": compute_metrics([0, 1, 1], [0.1, 0.9, 0.2], 0.5),
        }
        table = metrics_table(results)
        assert list(table["recall"]) == sorted(table["recall"], reverse=True)
        assert set(table["model"]) == {"a", "b"}


class TestFeatures:
    def test_sentiment_features_detect_polarity(self):
        s = pd.Series(["I love this, wonderful!", "I hate this, terrible!"])
        out = sentiment_features(s)
        assert out.loc[0, "vader_compound"] > out.loc[1, "vader_compound"]

    def test_sentiment_features_have_expected_columns(self):
        out = sentiment_features(pd.Series(["hello"]))
        for col in ("vader_neg", "vader_compound", "char_len", "n_defection_markers"):
            assert col in out.columns

    def test_defection_markers_counted(self):
        out = sentiment_features(pd.Series(["I am never flying with you again"]))
        assert out.loc[0, "n_defection_markers"] >= 1

    def test_upper_ratio_bounded(self):
        out = sentiment_features(pd.Series(["ALL CAPS", "lower", "12345"]))
        assert out["upper_ratio"].between(0, 1).all()

    def test_tfidf_fits_on_train_only(self):
        cfg = load_config()
        cfg["features"]["tfidf"]["min_df"] = 1
        train = ["delayed flight bad", "lost bag angry"]
        val = ["delayed again"]
        test = ["completely unseen vocabulary here"]
        bundle = build_tfidf(train, val, test, cfg)
        assert bundle.train.shape[0] == 2
        assert bundle.test.shape[1] == bundle.train.shape[1]
        # Unseen-vocabulary document maps to the all-zero row.
        assert bundle.test.nnz == 0
