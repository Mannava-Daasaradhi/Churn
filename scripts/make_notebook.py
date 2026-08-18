"""Generate the annotated walkthrough notebook.

The notebook is generated rather than hand-maintained so it cannot drift from
the pipeline modules it demonstrates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "notebooks" / "churn_text_analytics.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


CELLS = [
    md("""# Customer Churn Prediction Using Text Analytics

An annotated walkthrough of the pipeline. Every step calls the same modules the
production run uses (`src/`), so nothing here can drift from the real results.

**Read `docs/LABEL_DEFINITION.md` first.** Track A predicts churn *risk* from a
proxy label, not observed churn — that caveat governs how every number below
should be interpreted.

| Section | What it covers |
|---|---|
| 1 | Setup and configuration |
| 2 | Loading the data and building the customer-level label |
| 3 | Preprocessing, including bounded negation scope |
| 4 | The three feature layers |
| 5 | Training and evaluating the models |
| 6 | Explainability — what drives churn risk |
| 7 | Error analysis |
| 8 | Track B: the real-churn control |
"""),
    md("## 1. Setup"),
    code("""
import sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import load_config, set_seed

cfg = load_config(ROOT / "config" / "config.yaml")
set_seed(cfg["project"]["random_seed"])
print("seed:", cfg["project"]["random_seed"])
"""),
    md("""## 2. Data and the churn-risk label

The raw dataset is one row per *tweet*. The proposal's unit of analysis is one
row per *customer*, so messages are aggregated per author before labelling.

The label is deliberately **not** a keyword rule on the text — that would make
the task circular. It is built from CrowdFlower's independent human annotations:

> `churn_risk = 1` iff **every** message is annotated negative **and** at least
> one is attributed to a retention-critical service failure.
"""),
    code("""
from src.data import build_customer_dataset, label_report, load_tweets

tweets = load_tweets(cfg)
print("raw tweets:", tweets.shape)
tweets[["name", "airline", "airline_sentiment", "negativereason", "text"]].head()
"""),
    code("""
customers = build_customer_dataset(tweets, cfg)
label_report(customers)
"""),
    md("""### Sanity check: does the label behave plausibly?

If the label were noise, churn risk would be flat across airlines. It is not —
and the ordering matches these airlines' 2015 service reputations, which is
weak but real external validation.
"""),
    code("""
customers.groupby("airline")["churn_risk"].agg(["mean", "size"]).round(3).sort_values("mean")
"""),
    md("""### Leakage guard

The annotation columns that *define* the label must never become features.
`feature_frame()` strips them, along with the intermediate audit columns.
"""),
    code("""
from src.data import LABEL_SOURCE_COLUMNS, feature_frame

safe = feature_frame(customers)
print("model-safe columns:", list(safe.columns))
print("label-source columns excluded:", list(LABEL_SOURCE_COLUMNS))
"""),
    md("""## 3. Preprocessing

The interesting part is **negation scope**. `not happy` must not reduce to
`happy`, so tokens inside a negation scope are rewritten with a `neg_` prefix.

The scope must be **bounded**. An unbounded scope negates the rest of the
message — in `never flying again. Worst service` it would mark `worst service`
as negated and invert its meaning. The scope closes at a sentence boundary, a
clause break (`but`, `however`), or after 4 tokens.
"""),
    code("""
from src.preprocess import normalise

examples = [
    "@united I am NOT happy!! My flight was cancelled AGAIN & nobody helped.",
    "@USAirways I'm never flying with you again. Worst service.",
    "@SouthwestAir not bad, but the delay was annoying",
    "@JetBlue Thanks, that was a great flight!",
]
for text in examples:
    print(f"RAW : {text}")
    print(f"NORM: {normalise(text)}\\n")
"""),
    code("""
from src.preprocess import preprocess_frame

customers = customers.rename(columns={"text": "raw_text"})
customers = preprocess_frame(customers, cfg, text_col="raw_text", out_col="clean_text")
print(f"{len(customers)} customers after cleaning, churn rate {customers.churn_risk.mean():.3f}")
"""),
    md("""### Splitting

Split at the **customer** level. Splitting by message would leak: two messages
from the same person could land on opposite sides of the split.
"""),
    code("""
from scripts.run_pipeline import make_splits

splits = make_splits(customers, cfg)
for name, part in splits.items():
    print(f"{name:6s} n={len(part):5d}  churn={part.churn_risk.mean():.3f}")

y_tr = splits["train"]["churn_risk"].to_numpy()
y_va = splits["val"]["churn_risk"].to_numpy()
y_te = splits["test"]["churn_risk"].to_numpy()
"""),
    md("""## 4. Three feature layers

| Layer | Representation | What it adds |
|---|---|---|
| 1 | TF-IDF 1–2 grams | which words appear |
| 2 | + VADER + LDA topics | how negative, and about what |
| 3 | DistilBERT embeddings | meaning in context |

All vectorisers are fit on **train only**.
"""),
    code("""
from src.features import build_tfidf, build_tfidf_plus

tfidf = build_tfidf(splits["train"]["clean_text"], splits["val"]["clean_text"],
                    splits["test"]["clean_text"], cfg)
print("layer 1:", tfidf.train.shape)

plus = build_tfidf_plus(tfidf, splits, cfg)
print("layer 2:", plus.train.shape)
"""),
    code("""
from src.features import top_topic_words

for i, words in enumerate(top_topic_words(plus.extras["lda"], plus.extras["counts"], 8)):
    print(f"topic {i:2d}: {', '.join(words)}")
"""),
    md("""## 5. Models and evaluation

Class imbalance is handled by **loss reweighting**, not SMOTE: interpolating
between TF-IDF documents invents points that correspond to no real sentence.

Thresholds are tuned on **validation** and applied unchanged to test.
"""),
    code("""
from src.evaluate import best_f1_threshold, compute_metrics, metrics_table
from src.models import build_logreg, build_xgboost, fit_predict

results = {}

def run(name, model, train, val, test):
    _, p_va, p_te = fit_predict(model, train, y_tr, val, test)
    thr = best_f1_threshold(y_va, p_va)
    results[name] = compute_metrics(y_te, p_te, thr)
    print(f"{name}: recall={results[name]['recall']:.3f} f1={results[name]['f1']:.3f}")
    return p_te

run("LogReg + TF-IDF", build_logreg(cfg), tfidf.train, tfidf.val, tfidf.test)
run("LogReg + TF-IDF+Sent+LDA", build_logreg(cfg), plus.train, plus.val, plus.test)
xgb_probs = run("XGBoost + TF-IDF+Sent+LDA", build_xgboost(cfg, y_tr),
                plus.train, plus.val, plus.test)

metrics_table(results)
"""),
    md("""### Layer 3 — the transformer

Fine-tuning needs a GPU to be quick; skip this cell if you only want the
classical results.
"""),
    code("""
RUN_BERT = True  # set False to skip

if RUN_BERT:
    from src.models import finetune_distilbert
    _, _, p_va, p_te = finetune_distilbert(splits, cfg)
    thr = best_f1_threshold(y_va, p_va)
    results["DistilBERT (fine-tuned)"] = compute_metrics(y_te, p_te, thr)
    print(results["DistilBERT (fine-tuned)"])

metrics_table(results)
"""),
    md("""## 6. What drives churn risk

The deliverable is not a score but a ranked, actionable vocabulary.
"""),
    code("""
from src.explain import top_coefficients
from src.models import build_logreg

lr = build_logreg(cfg).fit(tfidf.train, y_tr)
terms = top_coefficients(lr, tfidf.feature_names, n=20)
terms[terms.direction == "churn"].head(20)
"""),
    md("""These cluster into three themes: **waiting** (`hour`, `hold`, `hr`),
**service failure** (`delayed`, `cancelled`) and **lost belongings** (`bag`).

Time-on-hold outranks anger — a retention team can trigger on duration language
in a live ticket instead of waiting for explicit cancellation intent.
"""),
    code("""
from src.explain import shap_top_features

shap_df = shap_top_features(xgb := build_xgboost(cfg, y_tr).fit(plus.train, y_tr),
                            plus.test[:400], plus.feature_names, n=15)
shap_df
"""),
    md("""`direction` is the sign of corr(feature value, SHAP value), **not** the sign
of mean SHAP. A strong feature pushes some customers toward churn and others
away, so its mean SHAP sits near zero even when its influence is large — using
the mean alone would label `vader_neg` as a *retention* signal, which is
backwards.
"""),
    md("""### An honest check

Explicit defection phrases ("never flying again") were never used to build the
label, so they test whether the model learned real churn language.
"""),
    code("""
from src.explain import defection_marker_recall

thr = results["XGBoost + TF-IDF+Sent+LDA"]["threshold"]
defection_marker_recall(splits["test"]["raw_text"], y_te, xgb_probs, thr)
"""),
    md("""## 7. Error analysis"""),
    code("""
from src.explain import error_analysis, error_pattern_stats

errors = error_analysis(splits["test"]["raw_text"], y_te, xgb_probs, thr, n=8)
for text in errors["missed_churners"].text.head(5):
    print("MISSED:", " ".join(str(text).split())[:150])
"""),
    code("""
pd.DataFrame(error_pattern_stats(splits["test"]["raw_text"], y_te, xgb_probs, thr)).T
"""),
    md("""**Failure mode 1 — sarcasm.** Missed churners score a *net positive* mean
sentiment. They are missed because they do not sound angry: *"Priority members
get first available seats. Awesome."* A lexicon takes `awesome` at face value.
This is the clearest argument in the project for contextual models.

**Failure mode 2 — volume ≠ severity.** False alarms are disproportionately
multi-message; the model scores accumulated complaint vocabulary rather than
severity. Even successfully *resolved* complaints get flagged, which points at
weighting the most recent message more heavily.
"""),
    md("""## 8. Track B — the real-churn control

Telco has a genuine observed churn label but no text. It shows what conventional
churn modelling achieves from what customers *do*.

The two tracks are different populations and are **never merged or averaged**.
"""),
    code("""
from src.data import load_telco
from src.telco import run_track_b

track_b = run_track_b(load_telco(cfg), cfg)
metrics_table(track_b["results"])
"""),
    md("""## Conclusion

1. Customer text carries substantial churn-risk signal.
2. Every layer of text understanding adds value — visible in PR-AUC before F1.
3. Contextual embeddings pay off at the top end, improving precision.
4. The output is actionable: it names the drivers.
5. The honest limitation is the label — Track A predicts churn *risk* via a
   proxy, because no public dataset pairs real text with real churn outcomes.

Full write-up: `reports/REPORT.md`.
"""),
]


def main() -> int:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=1)
    print(f"Wrote {OUT} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
