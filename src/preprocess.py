"""Text cleaning, negation-aware normalisation and lemmatisation."""
from __future__ import annotations

import html
import re
from functools import lru_cache

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HANDLE_RE = re.compile(r"@\w+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
# Keep sentence/clause punctuation as an explicit boundary token so the
# negation scope can be closed correctly, then discard it after scoping.
NON_ALPHA_RE = re.compile(r"[^a-z\s'.!?,;]")
BOUNDARY_RE = re.compile(r"[.!?,;]+")
BOUNDARY = "<b>"
MULTISPACE_RE = re.compile(r"\s+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")

# Negation cues open a scope; the scope closes at punctuation or a clause break.
NEGATORS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "cannot", "cant", "wont", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "shouldnt", "wouldnt", "couldnt", "hasnt", "havent",
    "hadnt", "aint", "without",
}
CLAUSE_BREAK = {"but", "however", "although", "though", "yet", "still"}

# Negation is assumed to reach at most this many tokens past the cue. Without a
# window a single "not" would negate the whole remaining message.
NEGATION_WINDOW = 4

CONTRACTIONS = {
    "n't": " not", "'re": " are", "'s": " is", "'d": " would",
    "'ll": " will", "'ve": " have", "'m": " am",
}

# Standard English stopwords MINUS negation cues and intensity words that carry
# churn signal ("never", "again", "no").
KEEP_ALWAYS = NEGATORS | {"again", "very", "too", "only", "more", "most", "why"}


@lru_cache(maxsize=1)
def _nltk_assets():
    """Load NLTK stopwords + lemmatiser once, downloading data if needed."""
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    stops = set(stopwords.words("english")) - KEEP_ALWAYS
    return stops, WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Lowercase and strip URLs, @handles, HTML and non-alphabetic noise."""
    if not isinstance(text, str):
        return ""
    out = html.unescape(text)
    out = HTML_TAG_RE.sub(" ", out)
    out = URL_RE.sub(" ", out)
    out = HANDLE_RE.sub(" ", out)
    out = out.lower()
    for src, dst in CONTRACTIONS.items():
        out = out.replace(src, dst)
    # "sooooo" -> "soo" keeps the emphasis without exploding the vocabulary.
    out = REPEAT_CHAR_RE.sub(r"\1\1", out)
    out = NON_ALPHA_RE.sub(" ", out)
    out = BOUNDARY_RE.sub(f" {BOUNDARY} ", out)
    return MULTISPACE_RE.sub(" ", out).strip()


def apply_negation_scope(tokens: list[str]) -> list[str]:
    """Prefix tokens inside a negation scope with ``neg_``.

    ``["not", "happy"] -> ["not", "neg_happy"]`` so that bag-of-words features
    can tell "not happy" from "happy". The scope closes at a sentence boundary,
    a clause break, or after :data:`NEGATION_WINDOW` tokens -- whichever is
    first -- so that "never again. worst service" does not negate "worst".
    """
    out: list[str] = []
    remaining = 0
    for tok in tokens:
        if tok == BOUNDARY:
            remaining = 0
            out.append(tok)
            continue
        if tok in NEGATORS:
            out.append(tok)
            remaining = NEGATION_WINDOW
            continue
        if tok in CLAUSE_BREAK:
            remaining = 0
            out.append(tok)
            continue
        if remaining > 0:
            out.append(f"neg_{tok}")
            remaining -= 1
        else:
            out.append(tok)
    return out


def normalise(text: str, lemmatize: bool = True, keep_negations: bool = True) -> str:
    """Full pipeline: clean -> tokenise -> negation scope -> stopwords -> lemmatise."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    tokens = cleaned.split()
    if keep_negations:
        tokens = apply_negation_scope(tokens)

    stops, lemmatiser = _nltk_assets()
    result: list[str] = []
    for tok in tokens:
        if tok == BOUNDARY:
            continue
        bare = tok[4:] if tok.startswith("neg_") else tok
        if bare in stops or len(bare) < 2:
            continue
        lemma = lemmatiser.lemmatize(bare) if lemmatize else bare
        result.append(f"neg_{lemma}" if tok.startswith("neg_") else lemma)
    return " ".join(result)


def preprocess_frame(
    df: pd.DataFrame,
    cfg,
    text_col: str = "text",
    out_col: str = "clean_text",
) -> pd.DataFrame:
    """Add a normalised text column and drop rows that clean to nothing."""
    pc = cfg["preprocess"]
    out = df.copy()
    out[out_col] = out[text_col].map(
        lambda t: normalise(
            t,
            lemmatize=bool(pc.get("lemmatize", True)),
            keep_negations=bool(pc.get("keep_negations", True)),
        )
    )
    min_chars = int(pc.get("min_chars", 3))
    out = out[out[out_col].str.len() >= min_chars]

    if pc.get("dedupe_near_identical", True):
        # Near-duplicate = identical after normalisation (bot/template tickets).
        out = out.drop_duplicates(subset=[out_col], keep="first")

    return out.reset_index(drop=True)
