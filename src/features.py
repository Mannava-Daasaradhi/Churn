"""Feature builders for the three escalating representations of customer text.

Layer 1  TF-IDF word n-grams          (bag of words, no semantics)
Layer 2  TF-IDF + VADER + LDA topics  (adds sentiment intensity and themes)
Layer 3  Transformer embeddings       (contextual meaning, negation, sarcasm)

Every feature here is computed *from the raw text only*, never from the
CrowdFlower annotations that define the label.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import StandardScaler

# Explicit defection language. NOT used to build the label -- tracked so the
# report can show whether models discover this signal on their own.
DEFECTION_MARKERS = (
    "never again", "never fly", "never flying", "never book", "switching to",
    "switch to", "last time", "done with", "cancel my", "cancelling my",
    "take my business", "lost a customer", "lost me", "no longer",
)


@dataclass
class FeatureBundle:
    """A fitted feature space plus the matrices it produced."""

    name: str
    train: sparse.csr_matrix | np.ndarray
    val: sparse.csr_matrix | np.ndarray
    test: sparse.csr_matrix | np.ndarray
    feature_names: list[str] = field(default_factory=list)
    vectorizer: object | None = None
    extras: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Layer 1 - TF-IDF
# --------------------------------------------------------------------------- #
def build_tfidf(train_text, val_text, test_text, cfg) -> FeatureBundle:
    """Fit TF-IDF on train only, then transform val/test (no leakage)."""
    tc = cfg["features"]["tfidf"]
    vec = TfidfVectorizer(
        ngram_range=tuple(tc["ngram_range"]),
        min_df=int(tc["min_df"]),
        max_df=float(tc["max_df"]),
        max_features=int(tc["max_features"]),
        sublinear_tf=bool(tc["sublinear_tf"]),
        strip_accents="unicode",
    )
    xtr = vec.fit_transform(train_text)
    return FeatureBundle(
        name="tfidf",
        train=xtr,
        val=vec.transform(val_text),
        test=vec.transform(test_text),
        feature_names=list(vec.get_feature_names_out()),
        vectorizer=vec,
    )


# --------------------------------------------------------------------------- #
# Layer 2 - sentiment + topics + surface statistics
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _vader():
    import nltk

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def sentiment_features(raw_text: pd.Series) -> pd.DataFrame:
    """VADER polarity plus surface signals.

    Uses RAW text on purpose so that capitalisation and punctuation emphasis
    (which VADER scores) survive preprocessing.
    """
    analyser = _vader()
    rows = []
    for text in raw_text:
        text = str(text)
        scores = analyser.polarity_scores(text)
        letters = [c for c in text if c.isalpha()]
        upper_ratio = (
            sum(c.isupper() for c in letters) / len(letters) if letters else 0.0
        )
        lowered = text.lower()
        rows.append(
            {
                "vader_neg": scores["neg"],
                "vader_neu": scores["neu"],
                "vader_pos": scores["pos"],
                "vader_compound": scores["compound"],
                "char_len": len(text),
                "word_count": len(text.split()),
                "exclaim_count": text.count("!"),
                "question_count": text.count("?"),
                "upper_ratio": upper_ratio,
                "n_defection_markers": sum(m in lowered for m in DEFECTION_MARKERS),
            }
        )
    return pd.DataFrame(rows, index=raw_text.index)


def build_topics(train_text, val_text, test_text, cfg):
    """Fit LDA on train counts and return per-document topic proportions."""
    lc = cfg["features"]["lda"]
    counts = CountVectorizer(max_df=0.9, min_df=5, max_features=10000)
    ctr = counts.fit_transform(train_text)
    lda = LatentDirichletAllocation(
        n_components=int(lc["n_topics"]),
        max_iter=int(lc["max_iter"]),
        learning_method="online",
        random_state=int(cfg["project"]["random_seed"]),
        n_jobs=-1,
    )
    ttr = lda.fit_transform(ctr)
    return (
        ttr,
        lda.transform(counts.transform(val_text)),
        lda.transform(counts.transform(test_text)),
        {"lda": lda, "counts": counts},
    )


def top_topic_words(lda, counts, n_words: int = 10) -> list[list[str]]:
    """Human-readable top words per LDA topic, for the report."""
    vocab = np.array(counts.get_feature_names_out())
    return [
        vocab[comp.argsort()[::-1][:n_words]].tolist() for comp in lda.components_
    ]


def build_tfidf_plus(tfidf: FeatureBundle, splits: dict, cfg) -> FeatureBundle:
    """Layer 2 = Layer 1 horizontally stacked with sentiment and topic features."""
    sent = {k: sentiment_features(v["raw_text"]) for k, v in splits.items()}
    scaler = StandardScaler()
    sent_tr = scaler.fit_transform(sent["train"].to_numpy())
    sent_va = scaler.transform(sent["val"].to_numpy())
    sent_te = scaler.transform(sent["test"].to_numpy())

    top_tr, top_va, top_te, topic_objs = build_topics(
        splits["train"]["clean_text"],
        splits["val"]["clean_text"],
        splits["test"]["clean_text"],
        cfg,
    )

    names = (
        list(tfidf.feature_names)
        + [f"sent__{c}" for c in sent["train"].columns]
        + [f"topic__{i}" for i in range(top_tr.shape[1])]
    )

    def stack(base, s, t):
        return sparse.hstack(
            [base, sparse.csr_matrix(s), sparse.csr_matrix(t)], format="csr"
        )

    return FeatureBundle(
        name="tfidf_sent_lda",
        train=stack(tfidf.train, sent_tr, top_tr),
        val=stack(tfidf.val, sent_va, top_va),
        test=stack(tfidf.test, sent_te, top_te),
        feature_names=names,
        vectorizer=tfidf.vectorizer,
        extras={"scaler": scaler, **topic_objs},
    )


# --------------------------------------------------------------------------- #
# Layer 3 - transformer embeddings
# --------------------------------------------------------------------------- #
def build_embeddings(splits: dict, cfg) -> FeatureBundle:
    """Mean-pooled frozen DistilBERT embeddings of the RAW customer text."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    ec = cfg["features"]["embeddings"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokeniser = AutoTokenizer.from_pretrained(ec["model_name"])
    model = AutoModel.from_pretrained(ec["model_name"]).to(device).eval()

    def encode(texts: pd.Series) -> np.ndarray:
        out: list[np.ndarray] = []
        batch = int(ec["batch_size"])
        items = [str(t) for t in texts]
        with torch.no_grad():
            for i in range(0, len(items), batch):
                enc = tokeniser(
                    items[i : i + batch],
                    padding=True,
                    truncation=True,
                    max_length=int(ec["max_length"]),
                    return_tensors="pt",
                ).to(device)
                hidden = model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(pooled.cpu().numpy())
        return np.vstack(out)

    dim = int(model.config.hidden_size)
    return FeatureBundle(
        name="bert_embeddings",
        train=encode(splits["train"]["raw_text"]),
        val=encode(splits["val"]["raw_text"]),
        test=encode(splits["test"]["raw_text"]),
        feature_names=[f"emb_{i}" for i in range(dim)],
    )
