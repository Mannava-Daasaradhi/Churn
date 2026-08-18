"""Build the v3 slide deck, replacing hypothesised numbers with measured ones.

The v2 deck is used as the design source: it is copied, its forward-looking
slides are rewritten with real results, and new results slides are inserted in
the same visual language. The originals are never modified.

Palette and drawing primitives live in :mod:`src.deck_theme`.
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches

from .deck_theme import (
    AMBER, BODY, LIGHT, MUTED, NAVY, TEAL, WHITE,
    _clear, _find, _fmt, _move_slide, _new_slide, _para, _rich, _rounded,
    _table, _textbox,
)


# --------------------------------------------------------------------------- #
# Slide content
# --------------------------------------------------------------------------- #
def _update_dataset_slide(slide, a: dict) -> None:
    """Slide 4: replace candidate datasets with what was actually used."""
    box = _find(slide, "TextBox 5")
    if box is None:
        return
    frame = box.text_frame
    _clear(frame)
    stats = a.get("label_stats", {})

    _rich(frame, [("Track A — real customer text: ", True, NAVY),
                  ("Twitter US Airline Sentiment", False, BODY)], first=True)
    _para(frame, f"{stats.get('n_messages_total', '?'):,} messages from "
                 f"{stats.get('n_customers', '?'):,} customers (Feb 2015). "
                 f"Unit of analysis: one customer = all their messages.", size=13)
    _rich(frame, [("Track B — real churn outcome: ", True, NAVY),
                  ("IBM Telco Customer Churn", False, BODY)])
    _para(frame, "7,043 customers, 26.5% observed churn — structured data only, no text.",
          size=13)
    _rich(frame, [("The honest problem: ", True, AMBER),
                  ("no public dataset pairs real customer text with a real churn "
                   "outcome.", False, BODY)])
    _para(frame, "So Track A uses a churn-RISK proxy label built from independent human "
                 "annotations (never keyword rules, which would be circular), and Track B "
                 "supplies the real-churn control. The tracks are never merged.", size=13)
    _para(frame, f"After cleaning: {a.get('n_after_clean', '?'):,} customers · "
                 f"churn-risk rate {_fmt(a.get('churn_rate_after_clean', 0), 3)} · "
                 f"stratified 70/15/15 split at customer level.", size=12.5, color=MUTED)

    # The v2 checklist described a plan; replace it with what was actually done.
    box = _find(slide, "TextBox 7")
    if box is None:
        return
    frame = box.text_frame
    _clear(frame)
    _para(frame, "PREPROCESSING — AS BUILT", size=13, bold=True, color=TEAL,
          space_after=8, first=True)
    for line, note in (
        ("Lowercase, strip URLs / handles / HTML", None),
        ("Expand contractions, squash char repeats", "“sooooo” → “soo”"),
        ("Tokenize + lemmatize (NLTK WordNet)", None),
        ("Remove stopwords — but KEEP negations", "“not happy” ≠ “happy”"),
        ("Bounded negation scope", "closes at clause / sentence / 4 tokens"),
        ("De-duplicate near-identical messages", None),
        ("Split at CUSTOMER level, stratified 70-15-15", None),
    ):
        _rich(frame, [("✓  ", True, TEAL), (line, False, BODY)], size=12.5,
              space_after=1 if note else 5)
        if note:
            _para(frame, f"      {note}", size=11.5, color=MUTED, space_after=5)


def _update_models_slide(slide, a: dict) -> None:
    """Slide 6: point the explainability line at the phrases actually found."""
    box = _find(slide, "TextBox 6")
    if box is None:
        return
    terms = [t["term"] for t in a.get("top_terms_logreg", [])
             if t.get("direction") == "churn"][:8]
    if not terms:
        return
    frame = box.text_frame
    _clear(frame)
    _rich(frame, [("Explainability — what the models actually found: ", True, NAVY)],
          first=True)
    _rich(frame, [
        ("SHAP on XGBoost and TF-IDF coefficients agree. Top churn signals: ", False, BODY),
        (", ".join(f"“{t}”" for t in terms), True, NAVY),
        (" — clustering into waiting, service failure and lost luggage.", False, BODY),
    ], size=13)


def _update_results_slide(slide, a: dict) -> None:
    """Slide 7: hypothesised outcome panel -> measured outcome panel."""
    title = _find(slide, "TextBox 4")
    if title is not None:
        frame = title.text_frame
        _clear(frame)
        _para(frame, "EVALUATION & MEASURED RESULTS", size=11, bold=True,
              color=TEAL, space_after=2, first=True)
        _para(frame, "How We Measure Success", size=30, bold=True, color=WHITE,
              space_after=0)

    res = a.get("results", {})
    base = res.get("LogReg + TF-IDF", {})
    plus = res.get("LogReg + TF-IDF+Sent+LDA", {})
    bert = res.get("DistilBERT (fine-tuned)", {})
    acc_floor = 1 - float(a.get("churn_rate_after_clean", 0))

    left = _find(slide, "TextBox 5")
    if left is not None:
        frame = left.text_frame
        _clear(frame)
        _rich(frame, [("Accuracy is misleading here: ", True, NAVY),
                      (f"predicting “nobody churns” already scores "
                       f"{acc_floor:.0%}. We optimise for what matters instead.",
                       False, BODY)], first=True)
        _rich(frame, [("Primary metric — recall on churners: ", True, NAVY),
                      ("a missed churner is a lost customer; a false alarm is just a "
                       "discount email.", False, BODY)])
        _rich(frame, [("Validation discipline: ", True, NAVY),
                      ("thresholds tuned on validation only; the test set was scored "
                       "exactly once. 5-fold CV agrees with the held-out split "
                       f"(recall {_fmt(a.get('cv_metrics', {}).get('recall', 0))}).",
                       False, BODY)])
        _rich(frame, [("Reported per model × feature set: ", True, NAVY),
                      ("precision, recall, F1, ROC-AUC, PR-AUC and the full confusion "
                       "matrix.", False, BODY)])

    panel = _find(slide, "TextBox 7")
    if panel is not None:
        frame = panel.text_frame
        _clear(frame)
        _para(frame, "MEASURED OUTCOME", size=13, bold=True, color=TEAL,
              space_after=8, first=True)
        _rich(frame, [("Hypothesis vs actual (F1):", True, NAVY)], size=13)
        for label, hyp, got in (
            ("TF-IDF baseline", "0.70", base.get("f1")),
            ("+ sentiment/topics", "0.75", plus.get("f1")),
            ("BERT fine-tuned", "0.80", bert.get("f1")),
        ):
            _rich(frame, [
                (f"{label}: ", False, BODY),
                (f"{hyp} → ", False, MUTED),
                (_fmt(got, 3), True, NAVY),
            ], size=12.5, space_after=2)
        _para(frame, "", size=6)
        _rich(frame, [("Ranking quality rises at every layer:", True, NAVY)], size=12.5)
        _rich(frame, [
            ("PR-AUC ", False, BODY),
            (f"{_fmt(base.get('pr_auc'))} → {_fmt(plus.get('pr_auc'))} "
             f"→ {_fmt(bert.get('pr_auc'))}", True, TEAL),
        ], size=12.5)
        _para(frame, "", size=6)
        _rich(frame, [("Delivered: ", True, NAVY),
                      ("comparison table, top-20 churn phrases, error analysis, "
                       "reproducible pipeline + report.", False, BODY)], size=12.5)


def _add_results_table_slide(prs, a: dict, page: str):
    slide = _new_slide(prs, "MODEL × FEATURE SET", "Results: Every Layer Adds Value", page)
    res = a.get("results", {})
    order = [
        ("LogReg + TF-IDF", "1 — bag of words"),
        ("LogReg + TF-IDF+Sent+LDA", "2 — + sentiment/topics"),
        ("XGBoost + TF-IDF+Sent+LDA", "2 — + sentiment/topics"),
        ("LogReg + BERT embeddings", "3 — embeddings"),
        ("DistilBERT (fine-tuned)", "3 — fine-tuned"),
    ]
    rows = [["Model", "Layer", "Recall", "Precision", "F1", "ROC-AUC", "PR-AUC"]]
    for name, layer in order:
        m = res.get(name)
        if not m:
            continue
        rows.append([name, layer, _fmt(m["recall"]), _fmt(m["precision"]),
                     _fmt(m["f1"]), _fmt(m["roc_auc"]), _fmt(m["pr_auc"])])

    _table(slide, Inches(0.62), Inches(1.72), Inches(12.10), rows,
           [3.30, 2.30, 1.30, 1.40, 1.20, 1.30, 1.30], row_height=Inches(0.40))

    best = max(res.items(), key=lambda kv: kv[1]["f1"]) if res else (None, {})
    _rounded(slide, Inches(0.62), Inches(4.42), Inches(12.10), Inches(1.62), WHITE)
    frame = _textbox(slide, Inches(0.85), Inches(4.58), Inches(11.64), Inches(1.35))
    _rich(frame, [("The layered comparison works. ", True, NAVY),
                  ("Running one evaluation over three feature sets isolates what each "
                   "layer of text understanding contributes.", False, BODY)],
          size=13.5, first=True)
    if best[0]:
        _rich(frame, [
            (f"{best[0]} is best overall (F1 {_fmt(best[1]['f1'])}, "
             f"ROC-AUC {_fmt(best[1]['roc_auc'])}). ", True, NAVY),
            ("It is the only model to improve precision materially — context and "
             "negation are exactly what bag-of-words cannot represent.", False, BODY),
        ], size=13)

    note = _textbox(slide, Inches(0.62), Inches(6.20), Inches(12.10), Inches(0.60))
    _rich(note, [("Note: ", True, AMBER),
                 ("Track A predicts churn RISK from a proxy label, not observed churn. "
                  "See the limitations slide.", False, MUTED)], size=11.5, first=True)
    return slide


def _add_drivers_slide(prs, a: dict, figures: Path, page: str):
    slide = _new_slide(prs, "EXPLAINABILITY", "What Actually Drives Churn Risk", page)
    image = figures / "top_terms_logreg.png"
    if image.is_file():
        slide.shapes.add_picture(str(image), Inches(0.62), Inches(1.70),
                                 height=Inches(4.30))

    frame = _textbox(slide, Inches(7.30), Inches(1.75), Inches(5.45), Inches(4.40))
    _para(frame, "THREE ACTIONABLE THEMES", size=12, bold=True, color=TEAL,
          space_after=10, first=True)
    for heading, terms, gloss in (
        ("1 · Waiting", "hour, hold, hr, still",
         "Time-on-hold is the strongest signal — stronger than anger."),
        ("2 · Service failure", "delayed, cancelled, delay, worst",
         "The core promise was broken."),
        ("3 · Lost belongings", "bag, luggage",
         "Concrete loss, not just inconvenience."),
    ):
        _rich(frame, [(heading + " — ", True, NAVY), (terms, True, TEAL)], size=13.5,
              space_after=1)
        _para(frame, gloss, size=12.5, color=BODY, space_after=9)

    _rich(frame, [("Why it matters: ", True, NAVY),
                  ("a retention team can trigger on duration language in a live ticket "
                   "instead of waiting for explicit cancellation intent.", False, BODY)],
          size=13)

    marker = a.get("defection_marker", {})
    if marker.get("n_customers_with_marker"):
        _para(frame, "", size=6)
        _rich(frame, [
            ("Honest check: ", True, AMBER),
            (f"phrases like “never flying again” were never used to build the "
             f"label. The model still caught "
             f"{_fmt(marker.get('recall_in_group', 0) * 100, 0)}% of true churners who "
             f"used one.", False, BODY),
        ], size=12.5)
    return slide


def _add_error_slide(prs, a: dict, page: str):
    slide = _new_slide(prs, "ERROR ANALYSIS", "Where — and Why — It Fails", page)
    patterns = a.get("error_patterns", {})
    fn = patterns.get("missed_churners", {})
    fp = patterns.get("false_alarms", {})
    true_v = patterns.get("true_churn", {}).get("mean_vader_compound", 0)
    all_p = patterns.get("all_test", {})

    _rounded(slide, Inches(0.62), Inches(1.70), Inches(5.95), Inches(4.05), WHITE)
    frame = _textbox(slide, Inches(0.88), Inches(1.90), Inches(5.45), Inches(3.75))
    _para(frame, "FAILURE MODE 1 — SARCASM", size=12, bold=True, color=TEAL,
          space_after=8, first=True)
    _rich(frame, [("Missed churners score ", False, BODY),
                  (f"{fn.get('mean_vader_compound', 0):+.3f}", True, NAVY),
                  (" mean sentiment — ", False, BODY),
                  ("net positive", True, AMBER),
                  (f" — against {true_v:+.3f} for true churn-risk customers.",
                   False, BODY)], size=13)
    _para(frame, "They are missed because they do not sound angry:", size=13,
          space_after=6)
    for quote in ("“Priority members get first available seats. Awesome.”",
                  "“yes, thanks but took forever”",
                  "“Unbelievable hypocrisy!!”"):
        _para(frame, quote, size=12.5, color=NAVY, italic=True, space_after=3)
    _para(frame, "", size=4)
    _rich(frame, [("A lexicon takes ", False, BODY), ("awesome", True, NAVY),
                  (" and ", False, BODY), ("thanks", True, NAVY),
                  (" at face value. This is the clearest argument in the project for "
                   "contextual models.", False, BODY)], size=12.5)

    _rounded(slide, Inches(6.78), Inches(1.70), Inches(5.95), Inches(4.05), WHITE)
    frame = _textbox(slide, Inches(7.04), Inches(1.90), Inches(5.45), Inches(3.75))
    _para(frame, "FAILURE MODE 2 — VOLUME ≠ SEVERITY", size=12, bold=True,
          color=TEAL, space_after=8, first=True)
    _rich(frame, [("False alarms are disproportionately multi-message: ", False, BODY),
                  (f"{_fmt(float(fp.get('pct_multi_message', 0)) * 100, 1)}%", True, NAVY),
                  (" sent more than one message vs ", False, BODY),
                  (f"{_fmt(float(all_p.get('pct_multi_message', 0)) * 100, 1)}%", True, NAVY),
                  (" overall.", False, BODY)], size=13)
    _para(frame, "The model scores accumulated complaint vocabulary rather than "
                 "severity.", size=13, space_after=6)
    _rich(frame, [("Tellingly they are only mildly negative ",  False, BODY),
                  (f"({fp.get('mean_vader_compound', 0):+.3f})", True, NAVY),
                  (" — less negative than genuine churn risk. So it is not "
                   "over-reacting to anger; it cannot tell a retention-critical failure "
                   "from ordinary grumbling.", False, BODY)], size=12.5)
    _para(frame, "", size=4)
    _rich(frame, [("Even resolved complaints are flagged: ", False, BODY),
                  ("“worked out after all. Thanks for your immediate reply!!”",
                   True, NAVY),
                  (" scores 0.96.", False, BODY)], size=12.5)

    foot = _textbox(slide, Inches(0.62), Inches(5.95), Inches(12.10), Inches(0.85))
    _rich(foot, [("The fix this points to: ", True, NAVY),
                 ("weight the most recent message more heavily, so successful service "
                  "recovery lowers the risk score. This dataset (median 1 message per "
                  "customer) cannot support it — it is the first thing to build on "
                  "richer data.", False, BODY)], size=13, first=True)
    return slide


def _add_limits_slide(prs, a: dict, b: dict, page: str):
    slide = _new_slide(prs, "VALIDITY", "What We Can and Cannot Claim", page)
    res_a, res_b = a.get("results", {}), b.get("results", {})
    best_a = max(res_a.items(), key=lambda kv: kv[1]["f1"]) if res_a else (None, {})
    best_b = max(res_b.items(), key=lambda kv: kv[1]["f1"]) if res_b else (None, {})

    _rounded(slide, Inches(0.62), Inches(1.70), Inches(5.95), Inches(2.35), WHITE)
    frame = _textbox(slide, Inches(0.88), Inches(1.88), Inches(5.45), Inches(2.05))
    _para(frame, "TRACK A — TEXT (proxy label)", size=12, bold=True, color=TEAL,
          space_after=8, first=True)
    if best_a[0]:
        _rich(frame, [(f"{best_a[0]}: ", True, NAVY),
                      (f"F1 {_fmt(best_a[1]['f1'])}, ROC-AUC {_fmt(best_a[1]['roc_auc'])}",
                       False, BODY)], size=13)
    _para(frame, f"{a.get('n_after_clean', '?'):,} customers · real customer text · "
                 f"churn-RISK proxy label from human annotations.", size=12.5)

    _rounded(slide, Inches(6.78), Inches(1.70), Inches(5.95), Inches(2.35), WHITE)
    frame = _textbox(slide, Inches(7.04), Inches(1.88), Inches(5.45), Inches(2.05))
    _para(frame, "TRACK B — STRUCTURED (real churn)", size=12, bold=True, color=TEAL,
          space_after=8, first=True)
    if best_b[0]:
        _rich(frame, [(f"{best_b[0]}: ", True, NAVY),
                      (f"F1 {_fmt(best_b[1]['f1'])}, ROC-AUC {_fmt(best_b[1]['roc_auc'])}",
                       False, BODY)], size=13)
    _para(frame, f"{b.get('n_customers', '?'):,} customers · observed churn "
                 f"{_fmt(b.get('churn_rate', 0), 3)} · no text at all.", size=12.5)

    _rounded(slide, Inches(0.62), Inches(4.25), Inches(12.10), Inches(2.45), WHITE, AMBER)
    frame = _textbox(slide, Inches(0.88), Inches(4.42), Inches(11.60), Inches(2.15))
    _para(frame, "THE LIMITATION, STATED PLAINLY", size=12, bold=True, color=AMBER,
          space_after=8, first=True)
    _rich(frame, [
        ("No public dataset pairs real customer text with a real churn outcome. ",
         True, NAVY),
        ("Track A therefore predicts churn RISK — sustained negative experience driven "
         "by a service failure — which is an antecedent of churn, not churn itself. The "
         "8-day collection window is too short to observe churn even in principle.",
         False, BODY)], size=13)
    _rich(frame, [
        ("The two tracks are different populations and are never merged or averaged. ",
         True, NAVY),
        (f"Text models reach F1 {_fmt(best_a[1].get('f1', 0))} on the text track while "
         f"structured-only models reach F1 {_fmt(best_b[1].get('f1', 0))} on the tabular "
         "track — consistent with our thesis, but qualitative context, not a controlled "
         "experiment.", False, BODY)], size=13)
    return slide


def _update_conclusion_slide(slide, a: dict) -> None:
    """Slide 8: roadmap becomes a record of what was done."""
    box = _find(slide, "TextBox 4")
    res = a.get("results", {})
    base = res.get("LogReg + TF-IDF", {})
    bert = res.get("DistilBERT (fine-tuned)", {})
    if box is not None:
        # This slide sits on the navy background: bullets teal, copy light.
        frame = box.text_frame
        _clear(frame)
        bullets = [
            ("Text carries real churn signal. ",
             f"A plain bag-of-words model already reaches ROC-AUC "
             f"{_fmt(base.get('roc_auc'))} on customer text alone."),
            ("Every layer of understanding paid off. ",
             f"PR-AUC climbed {_fmt(base.get('pr_auc'))} → {_fmt(bert.get('pr_auc'))} "
             "from word counts to a fine-tuned transformer — ranking quality improved "
             "before F1 did."),
            ("The output is actionable, not just a score. ",
             "It names waiting language, service failure and lost luggage as the "
             "drivers a retention team can act on."),
            ("And it fails informatively. ",
             "Sarcasm is where the expensive errors concentrate — the clearest case "
             "for contextual models."),
        ]
        for i, (lead, rest) in enumerate(bullets):
            _rich(frame, [("▪  ", True, TEAL), (lead, True, WHITE), (rest, False, LIGHT)],
                  size=15, space_after=10, first=(i == 0))

    labels = [
        ("Wk 1–2", "Data + EDA"), ("Wk 3–4", "Baseline models"),
        ("Wk 5–6", "BERT + tuning"), ("Wk 7", "Evaluation"), ("Wk 8", "Report + demo"),
    ]
    for i, name in enumerate(
        ["Rounded Rectangle 5", "Rounded Rectangle 6", "Rounded Rectangle 7",
         "Rounded Rectangle 8", "Rounded Rectangle 9"]
    ):
        shape = _find(slide, name)
        if shape is None:
            continue
        shape.fill.solid()
        shape.fill.fore_color.rgb = TEAL
        frame = shape.text_frame
        _clear(frame)
        _para(frame, f"✓  {labels[i][0]}", size=12, bold=True, color=WHITE,
              space_after=1, first=True, align=PP_ALIGN.CENTER)
        _para(frame, labels[i][1], size=11, color=WHITE, space_after=0,
              align=PP_ALIGN.CENTER)


def _renumber(prs) -> None:
    """Rewrite the page-number box on every slide after insertion."""
    for i, slide in enumerate(prs.slides, start=1):
        if i == 1:
            continue
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            text = shape.text_frame.text.strip()
            if text.isdigit() and len(text) <= 2 and Emu(shape.left).inches > 11.5:
                frame = shape.text_frame
                _clear(frame)
                _para(frame, f"{i:02d}", size=10, color=MUTED, first=True,
                      align=PP_ALIGN.RIGHT)


def build_deck(results_path: Path, source_pptx: Path, out_path: Path,
               figures_dir: Path) -> Path:
    with open(results_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    a = data.get("track_a", {})
    b = data.get("track_b", {})

    prs = Presentation(str(source_pptx))
    slides = list(prs.slides)

    _update_dataset_slide(slides[3], a)
    _update_models_slide(slides[5], a)
    _update_results_slide(slides[6], a)
    _update_conclusion_slide(slides[7], a)

    # New slides are appended, then moved in front of the conclusion.
    _add_results_table_slide(prs, a, "08")
    _add_drivers_slide(prs, a, figures_dir, "09")
    _add_error_slide(prs, a, "10")
    _add_limits_slide(prs, a, b, "11")

    total = len(prs.slides._sldIdLst)
    conclusion_index = 7
    for offset in range(4):
        _move_slide(prs, total - 4 + offset, conclusion_index + offset)

    _renumber(prs)
    prs.save(str(out_path))
    return out_path
