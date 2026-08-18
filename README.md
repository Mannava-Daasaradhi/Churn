# Customer Churn Prediction Using Text Analytics

Predicting which customers are about to leave from **what they write**, not just
what they do — and naming the phrases that drive the prediction.

**Course project — Text Analytics**
Mannav Daasaradhi (cb.ai.u4aid24030) · Manikanta Koushik (cb.ai.u4aid24037) ·
Prajith (cb.ai.u4aid24039) · Sakthi Charukesh (cb.ai.u4aid24049)

---

## Headline results

Held-out test set (1,130 customers), scored once. Full table in
[`reports/REPORT.md`](reports/REPORT.md).

| Model | Feature layer | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| DistilBERT (fine-tuned) | contextual embeddings | 0.839 | 0.724 | **0.777** | **0.890** | **0.847** |
| LogReg + BERT embeddings | contextual embeddings | **0.861** | 0.651 | 0.741 | 0.867 | 0.805 |
| XGBoost + TF-IDF+Sent+LDA | + sentiment & topics | 0.850 | 0.670 | 0.749 | 0.866 | 0.805 |
| LogReg + TF-IDF+Sent+LDA | + sentiment & topics | 0.815 | 0.670 | 0.735 | 0.861 | 0.800 |
| LogReg + TF-IDF | bag of words | 0.806 | 0.675 | 0.735 | 0.852 | 0.778 |

Every layer of text understanding adds measurable value, and the gain appears in
ranking quality (PR-AUC 0.778 → 0.847) before it appears in F1.

**Top churn signals learned:** waiting (`hour`, `hold`, `hr`), service failure
(`delayed`, `cancelled`, `delay`), lost belongings (`bag`).

## Read this before quoting a number

No reachable public dataset pairs **real customer text** with a **real churn
outcome**. Rather than fabricate the missing half, the project runs two tracks:

- **Track A** — real customer text (airline tweets), **churn-risk proxy label**
  built from independent human annotations.
- **Track B** — real, observed churn label (IBM Telco), **structured data only**.

Track A predicts churn **risk**, not observed churn. The tracks are different
populations and are never merged or averaged. The full definition, the
anti-circularity argument and the leakage controls are in
**[`docs/LABEL_DEFINITION.md`](docs/LABEL_DEFINITION.md)** — read it first.

## Quick start

```bash
pip install -r requirements.txt

python scripts/run_pipeline.py      # full run: both tracks, ~2 min on a GPU
python scripts/make_report.py       # render reports/REPORT.md from results
python scripts/make_deck.py         # build the v3 slide deck with real results
pytest tests/ -q                    # 43 tests
```

Datasets download automatically on first run. Useful flags:

```bash
python scripts/run_pipeline.py --no-bert    # skip transformer stages (CPU-friendly)
python scripts/run_pipeline.py --track a    # text track only
```

## How it works

```
raw tweets ──► customer-level aggregation ──► churn-risk label (annotations)
                        │
                        ▼
              clean · negation scope · lemmatise
                        │
        ┌───────────────┼───────────────────────┐
        ▼               ▼                       ▼
  Layer 1          Layer 2                  Layer 3
  TF-IDF 1-2gram   + VADER + LDA topics     DistilBERT embeddings
        │               │                       │
        └───────────────┴───────────────────────┘
                        ▼
        LogReg · XGBoost · fine-tuned DistilBERT
                        ▼
      recall-first evaluation · SHAP · churn phrases
```

Three design decisions worth knowing:

**Negation scope is bounded.** `not happy` must not become `happy`, so tokens in
a negation scope are rewritten (`not neg_happy`). The scope closes at a sentence
boundary, a clause break, or after 4 tokens — without that bound, one `not`
negates the rest of the message and inverts the meaning of later clauses.

**SMOTE is not used on the sparse text models.** Interpolating between TF-IDF
documents produces points corresponding to no real sentence. Loss reweighting is
used instead.

**Thresholds are tuned on validation, never on test.** A missed churner is a lost
customer; a false alarm is a discount email — so recall is the primary metric and
accuracy is reported but never optimised.

## Layout

```
config/config.yaml          all hyperparameters and the label definition
src/
  config.py                 config loading, seeding, path resolution
  data.py                   dataset loading, label construction, leakage guard
  preprocess.py             cleaning, bounded negation scope, lemmatisation
  features.py               TF-IDF · VADER · LDA · transformer embeddings
  models.py                 LogReg · XGBoost · DistilBERT fine-tuning loop
  evaluate.py               metrics, threshold selection, plots
  explain.py                SHAP, coefficients, error-pattern analysis
  telco.py                  Track B structured baseline
  report.py                 renders REPORT.md from results.json
  deck.py                   renders the v3 pptx from results.json
scripts/
  run_pipeline.py           end-to-end orchestrator
  make_report.py            report renderer
  make_deck.py              deck renderer
notebooks/
  churn_text_analytics.ipynb   annotated walkthrough
tests/                      43 tests (labelling, leakage, negation, metrics)
docs/LABEL_DEFINITION.md    what the label is and is not  ← read first
reports/
  REPORT.md                 the full written report
  results.json              every number, machine-readable
  figures/                  all plots
```

## Reproducibility

Every random seed is set from `config/config.yaml` (`random_seed: 42`). The
report and deck are **generated** from `reports/results.json`, so no number in
them can drift from the code that produced it. Re-running the pipeline
regenerates all three.

## Honest limitations

- The Track A label is a **proxy** for churn, not observed churn.
- The collection window is 8 days — too short to observe churn even in principle.
- One industry (US airlines), one channel (public Twitter), English only.
- Customers average under two messages, so sentiment *trajectory* over time could
  not be modelled.

The single change that would most strengthen this work is a dataset pairing
support transcripts with real churn outcomes.
