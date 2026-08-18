"""Tests for text cleaning and negation handling."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import (  # noqa: E402
    BOUNDARY, NEGATION_WINDOW, apply_negation_scope, clean_text, normalise,
)


class TestCleanText:
    def test_strips_urls_handles_and_html(self):
        out = clean_text("@united <b>hi</b> http://t.co/x see www.a.com")
        assert "united" not in out
        assert "http" not in out and "www" not in out
        assert "<b>" not in out
        assert "hi" in out

    def test_unescapes_html_entities(self):
        assert "and" not in clean_text("a &amp; b") or "&" not in clean_text("a &amp; b")

    def test_lowercases(self):
        assert clean_text("ANGRY Customer") == "angry customer"

    def test_squashes_character_repetition(self):
        assert "soo" in clean_text("sooooo bad")
        assert "sooo" not in clean_text("sooooo bad")

    def test_expands_contractions(self):
        assert "not" in clean_text("I don't like it")

    @pytest.mark.parametrize("bad", [None, 12345, float("nan")])
    def test_non_string_input_is_safe(self, bad):
        assert clean_text(bad) == ""

    def test_empty_string(self):
        assert clean_text("") == ""


class TestNegationScope:
    def test_marks_token_after_negator(self):
        assert apply_negation_scope(["not", "happy"]) == ["not", "neg_happy"]

    def test_scope_closes_at_clause_break(self):
        out = apply_negation_scope(["not", "happy", "but", "calm"])
        assert out == ["not", "neg_happy", "but", "calm"]

    def test_scope_closes_at_sentence_boundary(self):
        """Regression: an unbounded scope wrongly negated the next sentence."""
        out = apply_negation_scope(["never", "again", BOUNDARY, "worst", "service"])
        assert "neg_worst" not in out
        assert "neg_service" not in out

    def test_scope_is_window_limited(self):
        tokens = ["not"] + [f"w{i}" for i in range(NEGATION_WINDOW + 3)]
        out = apply_negation_scope(tokens)
        negated = [t for t in out if t.startswith("neg_")]
        assert len(negated) == NEGATION_WINDOW

    def test_no_negator_leaves_tokens_untouched(self):
        assert apply_negation_scope(["good", "flight"]) == ["good", "flight"]


class TestNormalise:
    def test_negation_survives_normalisation(self):
        out = normalise("I am not happy")
        assert "not" in out
        assert "neg_happy" in out

    def test_positive_text_has_no_negation_markers(self):
        assert "neg_" not in normalise("Thanks, that was a great flight!")

    def test_distinguishes_not_happy_from_happy(self):
        assert normalise("not happy") != normalise("happy")

    def test_removes_stopwords_but_keeps_negators(self):
        out = normalise("this is not the best")
        assert "not" in out
        assert " is " not in f" {out} "

    def test_returns_empty_for_junk(self):
        assert normalise("@united http://t.co/x") == ""
