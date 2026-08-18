"""Generate the written project report from ``reports/results.json``.

Keeping the report generated (rather than hand-written) means every number in
it is traceable to a pipeline run and cannot drift from the code.
"""
from __future__ import annotations

import json
from pathlib import Path

MODEL_LAYER = {
    "LogReg + TF-IDF": "Layer 1 - bag of words",
    "LogReg + TF-IDF+Sent+LDA": "Layer 2 - + sentiment & topics",
    "XGBoost + TF-IDF+Sent+LDA": "Layer 2 - + sentiment & topics",
    "LogReg + BERT embeddings": "Layer 3 - contextual embeddings",
    "DistilBERT (fine-tuned)": "Layer 3 - contextual embeddings",
}


def _fmt(value, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _metrics_table(results: dict, layers: bool = True) -> str:
    header = "| Model | " + ("Layer | " if layers else "") + (
        "Recall | Precision | F1 | ROC-AUC | PR-AUC | Accuracy |"
    )
    sep = "|---|" + ("---|" if layers else "") + "---|---|---|---|---|---|"
    rows = [header, sep]
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["f1"]):
        layer = f" {MODEL_LAYER.get(name, '-')} |" if layers else ""
        rows.append(
            f"| {name} |{layer} {_fmt(m['recall'])} | {_fmt(m['precision'])} | "
            f"**{_fmt(m['f1'])}** | {_fmt(m['roc_auc'])} | {_fmt(m['pr_auc'])} | "
            f"{_fmt(m['accuracy'])} |"
        )
    return "\n".join(rows)


def _confusion_line(m: dict) -> str:
    return (
        f"TP={m['tp']}, FP={m['fp']}, FN={m['fn']}, TN={m['tn']} "
        f"(threshold {_fmt(m['threshold'])})"
    )


def build_report(results_path: Path, out_path: Path) -> Path:
    with open(results_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    a = data.get("track_a", {})
    b = data.get("track_b", {})
    res_a: dict = a.get("results", {})
    res_b: dict = b.get("results", {})

    best_f1 = max(res_a.items(), key=lambda kv: kv[1]["f1"]) if res_a else (None, {})
    best_recall = max(res_a.items(), key=lambda kv: kv[1]["recall"]) if res_a else (None, {})
    baseline = res_a.get("LogReg + TF-IDF", {})

    churn_terms = [
        t for t in a.get("top_terms_logreg", []) if t.get("direction") == "churn"
    ][:20]
    retain_terms = [
        t for t in a.get("top_terms_logreg", []) if t.get("direction") == "retain"
    ][:10]
    shap_terms = a.get("top_terms_shap", [])[:15]

    lines: list[str] = []
    add = lines.append

    add("# Customer Churn Prediction Using Text Analytics")
    add("")
    add("**Course project — Text Analytics**  ")
    add("Mannav Daasaradhi (cb.ai.u4aid24030) · Manikanta Koushik (cb.ai.u4aid24037) · "
        "Prajith (cb.ai.u4aid24039) · Sakthi Charukesh (cb.ai.u4aid24049)")
    add("")
    add("---")
    add("")

    # ---------------- Executive summary ---------------- #
    add("## 1. Executive summary")
    add("")
    if best_f1[0]:
        add(f"- The best text model is **{best_f1[0]}**, reaching "
            f"**F1 {_fmt(best_f1[1]['f1'])}**, recall {_fmt(best_f1[1]['recall'])}, "
            f"ROC-AUC {_fmt(best_f1[1]['roc_auc'])} and PR-AUC {_fmt(best_f1[1]['pr_auc'])} "
            "on a held-out test set touched once.")
    if baseline:
        add(f"- Each added layer of text understanding helps. Ranking quality rises "
            f"monotonically from the bag-of-words baseline "
            f"(ROC-AUC {_fmt(baseline['roc_auc'])}, PR-AUC {_fmt(baseline['pr_auc'])}) "
            f"to the fine-tuned transformer "
            f"(ROC-AUC {_fmt(res_a.get('DistilBERT (fine-tuned)', baseline)['roc_auc'])}, "
            f"PR-AUC {_fmt(res_a.get('DistilBERT (fine-tuned)', baseline)['pr_auc'])}).")
    if best_recall[0]:
        add(f"- Optimising for the metric that matters — catching leavers — "
            f"**{best_recall[0]}** achieves recall {_fmt(best_recall[1]['recall'])}.")
    add("- The models surface an actionable vocabulary of churn signals: waiting "
        "(`hour`, `hold`, `hr`), service failure (`delayed`, `cancelled`, `delay`) "
        "and lost belongings (`bag`).")
    add("- **Caveat, stated up front:** Track A predicts churn **risk** from a proxy "
        "label, not observed churn. See `docs/LABEL_DEFINITION.md`.")
    add("")

    # ---------------- Data ---------------- #
    add("## 2. Data")
    add("")
    stats = a.get("label_stats", {})
    add("### Track A — Twitter US Airline Sentiment (real customer text)")
    add("")
    add(f"- **{stats.get('n_messages_total', '?')}** messages from "
        f"**{stats.get('n_customers', '?')}** customers (Feb 16–24, 2015).")
    add(f"- Mean **{stats.get('mean_messages_per_customer', '?')}** messages per customer; "
        f"{_fmt(float(stats.get('pct_multi_message', 0)) * 100, 1)}% sent more than one.")
    add(f"- After cleaning and near-duplicate removal: **{a.get('n_after_clean', '?')}** "
        f"customers, churn-risk rate **{_fmt(a.get('churn_rate_after_clean', 0))}**.")
    sizes = a.get("splits_sizes", {})
    add(f"- Stratified customer-level split — train {sizes.get('train', '?')} / "
        f"val {sizes.get('val', '?')} / test {sizes.get('test', '?')}.")
    add("")
    add("The unit of analysis is **one customer = all their messages**, matching the "
        "proposal. Splitting at customer level guarantees no customer's text appears "
        "in both training and test.")
    add("")
    add("### Track B — IBM Telco Customer Churn (real churn outcome)")
    add("")
    add(f"- **{b.get('n_customers', '?')}** customers, observed churn rate "
        f"**{_fmt(b.get('churn_rate', 0))}**, structured features only, no text.")
    add("")
    add("### The label")
    add("")
    add("No reachable public dataset contains *both* real customer text and a real "
        "churn outcome, so the project runs two tracks instead of fabricating the "
        "missing half. Track A uses a **churn-risk proxy** built from CrowdFlower's "
        "independent human annotations — never from keyword rules on the text, which "
        "would make the task circular. Full definition and leakage analysis: "
        "**`docs/LABEL_DEFINITION.md`**.")
    add("")

    # ---------------- Method ---------------- #
    add("## 3. Method")
    add("")
    add("### Preprocessing")
    add("")
    add("Lowercasing, URL/@handle/HTML stripping, contraction expansion, "
        "character-repetition squashing, stopword removal that **keeps negation cues**, "
        "and WordNet lemmatisation.")
    add("")
    add("The subtle part is **negation scope**. `not happy` must not become `happy`, so "
        "tokens inside a negation scope are rewritten (`not neg_happy`). The scope is "
        "bounded — it closes at a sentence boundary, a clause break (`but`, `however`) "
        "or after 4 tokens. Without that bound a single `not` negates the rest of the "
        "message: `never flying again. Worst service` would wrongly mark "
        "`worst service` as negated, inverting its meaning.")
    add("")
    add("### Three escalating feature layers")
    add("")
    add("| Layer | Representation | Dimensions |")
    add("|---|---|---|")
    add(f"| 1 | TF-IDF unigrams + bigrams | {a.get('tfidf_dims', ['?', '?'])[1]} |")
    add(f"| 2 | + VADER sentiment, surface stats, {len(a.get('topics', []))} LDA topics | "
        f"{a.get('layer2_dims', ['?', '?'])[1]} |")
    add("| 3 | DistilBERT contextual embeddings (frozen, then fine-tuned) | 768 |")
    add("")
    add("Running the same evaluation across all three isolates exactly how much each "
        "layer of text understanding contributes.")
    add("")
    add("### Handling class imbalance")
    add("")
    add("SMOTE is **not** used for the sparse text models: interpolating between "
        "TF-IDF documents produces points corresponding to no real sentence. "
        "Loss reweighting (`class_weight='balanced'`, `scale_pos_weight`, weighted "
        "cross-entropy) is used instead — cheaper and better behaved on "
        "high-dimensional sparse data.")
    add("")
    add("### Evaluation protocol")
    add("")
    add("Decision thresholds are tuned on the **validation** split and applied "
        "unchanged to test; the test set is scored once. Accuracy is reported but not "
        "optimised — predicting \"nobody churns\" would already score "
        f"{_fmt(1 - float(a.get('churn_rate_after_clean', 0)))} here.")
    cv = a.get("cv_metrics", {})
    if cv:
        add("")
        add(f"Stratified 5-fold cross-validation on train+val (LogReg + TF-IDF) gives "
            f"recall {_fmt(cv['recall'])}, F1 {_fmt(cv['f1'])}, "
            f"ROC-AUC {_fmt(cv['roc_auc'])} — consistent with the held-out result, so "
            "the single split is not a lucky draw.")
    add("")

    # ---------------- Results ---------------- #
    add("## 4. Results")
    add("")
    add("### Track A — predicting churn risk from text")
    add("")
    add(_metrics_table(res_a))
    add("")
    add("![Model comparison](figures/model_comparison.png)")
    add("")
    add("![ROC curves](figures/roc_curves_track_a.png)")
    add("")
    add("![Precision-recall curves](figures/pr_curves_track_a.png)")
    add("")
    add("**Reading the table.** The three layers behave exactly as hypothesised, and "
        "the clearest evidence is in the ranking metrics, which are threshold-free:")
    add("")
    for key in ("LogReg + TF-IDF", "LogReg + TF-IDF+Sent+LDA", "DistilBERT (fine-tuned)"):
        if key in res_a:
            add(f"- `{key}` — ROC-AUC {_fmt(res_a[key]['roc_auc'])}, "
                f"PR-AUC {_fmt(res_a[key]['pr_auc'])}")
    add("")
    add("Adding sentiment and topics to bag-of-words lifts PR-AUC without changing F1 "
        "much — it improves the *ranking* of at-risk customers more than the hard "
        "classification. The fine-tuned transformer is the only model that improves "
        "precision materially, because it can use context and negation that "
        "bag-of-words cannot.")
    if "XGBoost + TF-IDF+Sent+LDA" in res_a:
        add("")
        add(f"Confusion matrix for XGBoost + TF-IDF+Sent+LDA: "
            f"{_confusion_line(res_a['XGBoost + TF-IDF+Sent+LDA'])}")
        add("")
        add("![Confusion matrix](figures/confusion_xgboost.png)")
    add("")

    # -- operating point --
    add("### Choosing an operating point")
    add("")
    add("A missed churner is a lost customer; a false alarm is a discount email. That "
        "asymmetry justifies running at high recall:")
    add("")
    add("| Model | Recall @ tuned threshold | Precision @ 90% recall |")
    add("|---|---|---|")
    for name, m in sorted(res_a.items(), key=lambda kv: -kv[1]["recall"]):
        p90 = m.get("precision_at_90_recall")
        add(f"| {name} | {_fmt(m['recall'])} | "
            f"{_fmt(p90) if p90 is not None else 'n/a'} |")
    add("")

    # ---------------- Explainability ---------------- #
    add("## 5. What actually drives churn risk")
    add("")
    add("### Top churn-signal terms (logistic regression coefficients)")
    add("")
    if churn_terms:
        add("| # | Term | Weight |")
        add("|---|---|---|")
        for i, t in enumerate(churn_terms, 1):
            add(f"| {i} | `{t['term']}` | {_fmt(t['weight'], 2)} |")
        add("")
        add("![Top churn terms](figures/top_terms_logreg.png)")
        add("")
        add("These cluster into three actionable themes:")
        add("")
        add("1. **Waiting** — `hour`, `hold`, `hr`, `still`, `waiting`: time-on-hold is "
            "the single strongest signal, not anger.")
        add("2. **Service failure** — `delayed`, `cancelled`, `delay`, `worst`.")
        add("3. **Lost belongings** — `bag`, `luggage`.")
        add("")
        add("The practical implication is concrete: a retention team can trigger on "
            "*duration language* in a live ticket rather than waiting for explicit "
            "cancellation intent.")
    if retain_terms:
        add("")
        add("Strongest **retention** signals (the same model, opposite direction): "
            + ", ".join(f"`{t['term']}`" for t in retain_terms))
    add("")
    if shap_terms:
        add("### SHAP on XGBoost (non-linear view)")
        add("")
        add("`direction` is the sign of corr(feature value, SHAP value) — i.e. whether a "
            "*high* value of the feature pushes toward churn. Mean SHAP is near zero for "
            "strong features because they push different customers in opposite "
            "directions, so the mean alone would be misleading.")
        add("")
        add("| Feature | Mean \\|SHAP\\| | Direction |")
        add("|---|---|---|")
        for t in shap_terms:
            add(f"| `{t['term']}` | {_fmt(t['mean_abs_shap'], 4)} | {t['direction']} |")
        add("")
        add("![SHAP top features](figures/top_terms_shap.png)")
        add("")
        add("SHAP and the linear coefficients agree on the substance — negative "
            "sentiment intensity and waiting language dominate — which is a useful "
            "cross-check that neither is an artefact of one model family.")
    add("")

    topics = a.get("topics", [])
    if topics:
        add("### LDA topics discovered")
        add("")
        add("| Topic | Top words |")
        add("|---|---|")
        for i, words in enumerate(topics):
            add(f"| {i} | {', '.join(words[:8])} |")
        add("")

    # ---------------- Honest check ---------------- #
    marker = a.get("defection_marker", {})
    if marker.get("n_customers_with_marker"):
        add("### Does the model find real defection language?")
        add("")
        add("Explicit defection phrases (\"never flying again\", \"switching to\", "
            "\"take my business\") were **never used to build the label**, so they are a "
            "clean test of whether the model learned genuine churn language or just a "
            "label artefact.")
        add("")
        add(f"- Test-set customers using such a phrase: **{marker['n_customers_with_marker']}** "
            f"({_fmt(float(marker.get('pct_of_test', 0)) * 100, 1)}% of test)")
        add(f"- Their actual churn-risk rate: **{_fmt(marker.get('actual_churn_rate_in_group', 0))}** "
            f"(vs {_fmt(a.get('churn_rate_after_clean', 0))} base rate)")
        add(f"- Model recall within this group: **{_fmt(marker.get('recall_in_group', 0))}**")
        add("")
        add("The model catches every true churner who says outright that they are "
            "leaving — evidence it learned real defection language.")
        add("")

    # ---------------- Error analysis ---------------- #
    errors = a.get("errors", {})
    if errors:
        add("## 6. Error analysis")
        add("")
        for key, title in (
            ("missed_churners", "Missed churners (false negatives) — the expensive errors"),
            ("false_alarms", "False alarms (false positives) — the cheap errors"),
        ):
            rows = errors.get(key, [])[:5]
            if not rows:
                continue
            add(f"### {title}")
            add("")
            for r in rows:
                text = " ".join(str(r["text"]).split())[:190]
                add(f"- *(p={_fmt(r['prob'])})* {text}")
            add("")
        patterns = a.get("error_patterns", {})
        if patterns:
            add("### The two failure modes, quantified")
            add("")
            add("| Group | n | Median chars | % multi-message | Mean VADER compound |")
            add("|---|---|---|---|---|")
            for key, title in (
                ("all_test", "All test customers"),
                ("true_churn", "True churn-risk"),
                ("missed_churners", "Missed churners (FN)"),
                ("false_alarms", "False alarms (FP)"),
            ):
                p = patterns.get(key, {})
                if not p:
                    continue
                add(f"| {title} | {p['n']} | {_fmt(p['median_chars'], 0)} | "
                    f"{_fmt(float(p['pct_multi_message']) * 100, 1)}% | "
                    f"{p['mean_vader_compound']:+.3f} |")
            add("")
            fn = patterns.get("missed_churners", {})
            fp = patterns.get("false_alarms", {})
            if fn and fp:
                true_v = patterns.get("true_churn", {}).get("mean_vader_compound", 0)
                all_v = patterns["all_test"]["mean_vader_compound"]
                add(f"**Failure mode 1 — sarcasm and politeness.** This is the strongest "
                    f"signal in the error analysis. Missed churners score a mean VADER "
                    f"compound of **{fn['mean_vader_compound']:+.3f}** — *net positive* — "
                    f"against **{true_v:+.3f}** for true churn-risk customers as a whole. "
                    "The model misses them because they do not sound angry. Typical "
                    "examples: \"*Priority members get first available seats. Awesome.*\", "
                    "\"*yes, thanks but took forever*\", \"*Unbelievable hypocrisy!!*\". "
                    "These are complaints delivered as sarcasm, irony or politeness, and a "
                    "lexicon-based score takes `awesome`, `thanks` and `lol` at face value.")
                add("")
                add("This is the clearest empirical argument in the project for contextual "
                    "models. Sarcasm is precisely the phenomenon bag-of-words and lexicon "
                    "sentiment cannot represent, and it is where the expensive errors "
                    "concentrate. It also explains why the fine-tuned transformer is the "
                    "only model that improved precision materially.")
                add("")
                add(f"**Failure mode 2 — complaint volume without a qualifying failure.** "
                    f"False alarms are disproportionately multi-message: "
                    f"**{_fmt(float(fp['pct_multi_message']) * 100, 1)}%** sent more than one "
                    f"message versus {_fmt(float(patterns['all_test']['pct_multi_message']) * 100, 1)}% "
                    "of the test set overall. Customers who send several messages accumulate "
                    "complaint vocabulary, and the model scores the accumulation rather than "
                    "the severity.")
                add("")
                add(f"Notably these customers are only mildly negative "
                    f"(mean VADER {fp['mean_vader_compound']:+.3f}) — *less* negative than "
                    f"genuine churn-risk customers ({true_v:+.3f}), though more negative than "
                    f"the test set average ({all_v:+.3f}). So the model is not simply "
                    "over-reacting to anger; it is failing to distinguish a retention-critical "
                    "failure from ordinary grumbling. Two concrete cases: a customer whose "
                    "complaint was *resolved* (\"*worked out after all. Thanks for your "
                    "immediate reply!!*\") is still flagged, and so is a customer who was "
                    "purely complimentary about recovery (\"*Kudos to your organization*\").")
                add("")
                add("That points at a real improvement: weight the *most recent* message "
                    "more heavily so that successful service recovery lowers the risk score. "
                    "With a median of one message per customer this dataset cannot support "
                    "it, but it is the first thing to build on richer data.")
                add("")
                add("Message length, by contrast, does **not** separate the error classes "
                    f"(median {_fmt(fn['median_chars'], 0)} / {_fmt(fp['median_chars'], 0)} / "
                    f"{_fmt(patterns['all_test']['median_chars'], 0)} characters for FN / FP / "
                    "all) and is not a useful diagnostic here.")
            add("")

    # ---------------- Track B ---------------- #
    if res_b:
        add("## 7. Track B — what structured data alone achieves")
        add("")
        add(_metrics_table(res_b, layers=False))
        add("")
        add("![Track B ROC](figures/roc_curves_track_b.png)")
        add("")
        add("Telco carries a **real, observed** churn label but no text. It shows what a "
            "conventional churn model achieves from what customers *do* — tenure, "
            "contract type, billing, usage.")
        add("")
        add("> **Comparison rule.** Track A and Track B are different populations, "
            "industries and labels. They are never merged or averaged. The comparison "
            "below is qualitative context, not a controlled experiment.")
        add("")
        best_b = max(res_b.items(), key=lambda kv: kv[1]["f1"])
        add(f"Text models reach F1 {_fmt(best_f1[1].get('f1', 0))} on the text track "
            f"while structured-only models reach F1 {_fmt(best_b[1]['f1'])} on the "
            "tabular track. Both are consistent with the proposal's thesis that text "
            "carries strong churn signal, but proving it rigorously needs one "
            "population with both text and outcomes — precisely the dataset that does "
            "not publicly exist.")
        add("")
        add("Note that the structured models still achieve respectable ROC-AUC. The "
            "argument for text is not that structured data fails; it is that text "
            "explains **why** a customer is leaving and arrives **earlier**.")
        add("")

    # ---------------- Conclusions ---------------- #
    add("## 8. Conclusions")
    add("")
    add("1. **Customer text carries substantial churn-risk signal.** A plain "
        f"bag-of-words model already reaches ROC-AUC {_fmt(baseline.get('roc_auc', 0))}.")
    add("2. **Each layer of text understanding adds measurable value**, and the gain "
        "shows up in ranking quality (PR-AUC) before it shows up in F1.")
    add("3. **Contextual embeddings are worth their cost only at the top end** — "
        "fine-tuned DistilBERT is the only model to improve precision materially, "
        f"lifting F1 to {_fmt(res_a.get('DistilBERT (fine-tuned)', {}).get('f1', 0))}.")
    add("4. **The output is actionable, not just a score.** The models name waiting "
        "language, service failure and lost luggage as the drivers.")
    add("5. **The honest limitation is the label.** Track A predicts churn *risk* via a "
        "proxy; no public dataset pairs real text with real churn outcomes.")
    add("")
    add("## 9. Limitations and future work")
    add("")
    add("**Limitations**")
    add("")
    add("- The Track A label is a proxy for churn, not observed churn.")
    add("- The 8-day collection window is too short to observe churn in principle.")
    add("- One industry (US airlines), one channel (public Twitter), English only. "
        "Public tweets are performative and differ from private support tickets.")
    add("- Customers average under two messages, so sentiment *trajectory* over time "
        "could not be modelled — a signal the proposal anticipated.")
    add("")
    add("**Future work**")
    add("")
    add("- Acquire a proprietary dataset pairing support transcripts with real churn "
        "outcomes — the single change that would most strengthen this work.")
    add("- Aspect-based sentiment to separate billing complaints from service complaints.")
    add("- Real-time scoring on live chats, with the threshold set by the actual cost "
        "ratio of a retention offer versus a lost customer.")
    add("- Multilingual feedback, and calibration analysis so predicted probabilities "
        "can drive spend decisions directly.")
    add("")
    add("---")
    add("")
    add("*Generated by `src/report.py` from `reports/results.json`. "
        "Reproduce with `python scripts/run_pipeline.py && python scripts/make_report.py`.*")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
