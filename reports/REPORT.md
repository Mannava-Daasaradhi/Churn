# Customer Churn Prediction Using Text Analytics

**Course project — Text Analytics**  
Mannav Daasaradhi (cb.ai.u4aid24030) · Manikanta Koushik (cb.ai.u4aid24037) · Prajith (cb.ai.u4aid24039) · Sakthi Charukesh (cb.ai.u4aid24049)

---

## 1. Executive summary

- The best text model is **DistilBERT (fine-tuned)**, reaching **F1 0.777**, recall 0.839, ROC-AUC 0.890 and PR-AUC 0.847 on a held-out test set touched once.
- Each added layer of text understanding helps. Ranking quality rises monotonically from the bag-of-words baseline (ROC-AUC 0.852, PR-AUC 0.777) to the fine-tuned transformer (ROC-AUC 0.890, PR-AUC 0.847).
- Optimising for the metric that matters — catching leavers — **LogReg + BERT embeddings** achieves recall 0.861.
- The models surface an actionable vocabulary of churn signals: waiting (`hour`, `hold`, `hr`), service failure (`delayed`, `cancelled`, `delay`) and lost belongings (`bag`).
- **Caveat, stated up front:** Track A predicts churn **risk** from a proxy label, not observed churn. See `docs/LABEL_DEFINITION.md`.

## 2. Data

### Track A — Twitter US Airline Sentiment (real customer text)

- **14402** messages from **7624** customers (Feb 16–24, 2015).
- Mean **1.889** messages per customer; 38.6% sent more than one.
- After cleaning and near-duplicate removal: **7529** customers, churn-risk rate **0.406**.
- Stratified customer-level split — train 5270 / val 1129 / test 1130.

The unit of analysis is **one customer = all their messages**, matching the proposal. Splitting at customer level guarantees no customer's text appears in both training and test.

### Track B — IBM Telco Customer Churn (real churn outcome)

- **7043** customers, observed churn rate **0.265**, structured features only, no text.

### The label

No reachable public dataset contains *both* real customer text and a real churn outcome, so the project runs two tracks instead of fabricating the missing half. Track A uses a **churn-risk proxy** built from CrowdFlower's independent human annotations — never from keyword rules on the text, which would make the task circular. Full definition and leakage analysis: **`docs/LABEL_DEFINITION.md`**.

## 3. Method

### Preprocessing

Lowercasing, URL/@handle/HTML stripping, contraction expansion, character-repetition squashing, stopword removal that **keeps negation cues**, and WordNet lemmatisation.

The subtle part is **negation scope**. `not happy` must not become `happy`, so tokens inside a negation scope are rewritten (`not neg_happy`). The scope is bounded — it closes at a sentence boundary, a clause break (`but`, `however`) or after 4 tokens. Without that bound a single `not` negates the rest of the message: `never flying again. Worst service` would wrongly mark `worst service` as negated, inverting its meaning.

### Three escalating feature layers

| Layer | Representation | Dimensions |
|---|---|---|
| 1 | TF-IDF unigrams + bigrams | 12163 |
| 2 | + VADER sentiment, surface stats, 12 LDA topics | 12185 |
| 3 | DistilBERT contextual embeddings (frozen, then fine-tuned) | 768 |

Running the same evaluation across all three isolates exactly how much each layer of text understanding contributes.

### Handling class imbalance

SMOTE is **not** used for the sparse text models: interpolating between TF-IDF documents produces points corresponding to no real sentence. Loss reweighting (`class_weight='balanced'`, `scale_pos_weight`, weighted cross-entropy) is used instead — cheaper and better behaved on high-dimensional sparse data.

### Evaluation protocol

Decision thresholds are tuned on the **validation** split and applied unchanged to test; the test set is scored once. Accuracy is reported but not optimised — predicting "nobody churns" would already score 0.594 here.

Stratified 5-fold cross-validation on train+val (LogReg + TF-IDF) gives recall 0.752, F1 0.731, ROC-AUC 0.850 — consistent with the held-out result, so the single split is not a lucky draw.

## 4. Results

### Track A — predicting churn risk from text

| Model | Layer | Recall | Precision | F1 | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|---|---|---|---|
| DistilBERT (fine-tuned) | Layer 3 - contextual embeddings | 0.839 | 0.724 | **0.777** | 0.890 | 0.847 | 0.804 |
| XGBoost + TF-IDF+Sent+LDA | Layer 2 - + sentiment & topics | 0.850 | 0.670 | **0.749** | 0.866 | 0.805 | 0.769 |
| LogReg + BERT embeddings | Layer 3 - contextual embeddings | 0.861 | 0.651 | **0.741** | 0.867 | 0.805 | 0.756 |
| LogReg + TF-IDF+Sent+LDA | Layer 2 - + sentiment & topics | 0.815 | 0.670 | **0.735** | 0.861 | 0.800 | 0.762 |
| LogReg + TF-IDF | Layer 1 - bag of words | 0.806 | 0.675 | **0.735** | 0.852 | 0.777 | 0.764 |

![Model comparison](figures/model_comparison.png)

![ROC curves](figures/roc_curves_track_a.png)

![Precision-recall curves](figures/pr_curves_track_a.png)

**Reading the table.** The three layers behave exactly as hypothesised, and the clearest evidence is in the ranking metrics, which are threshold-free:

- `LogReg + TF-IDF` — ROC-AUC 0.852, PR-AUC 0.777
- `LogReg + TF-IDF+Sent+LDA` — ROC-AUC 0.861, PR-AUC 0.800
- `DistilBERT (fine-tuned)` — ROC-AUC 0.890, PR-AUC 0.847

Adding sentiment and topics to bag-of-words lifts PR-AUC without changing F1 much — it improves the *ranking* of at-risk customers more than the hard classification. The fine-tuned transformer is the only model that improves precision materially, because it can use context and negation that bag-of-words cannot.

Confusion matrix for XGBoost + TF-IDF+Sent+LDA: TP=390, FP=192, FN=69, TN=479 (threshold 0.366)

![Confusion matrix](figures/confusion_xgboost.png)

### Choosing an operating point

A missed churner is a lost customer; a false alarm is a discount email. That asymmetry justifies running at high recall:

| Model | Recall @ tuned threshold | Precision @ 90% recall |
|---|---|---|
| LogReg + BERT embeddings | 0.861 | 0.644 |
| XGBoost + TF-IDF+Sent+LDA | 0.850 | 0.619 |
| DistilBERT (fine-tuned) | 0.839 | 0.655 |
| LogReg + TF-IDF+Sent+LDA | 0.815 | 0.605 |
| LogReg + TF-IDF | 0.806 | 0.602 |

## 5. What actually drives churn risk

### Top churn-signal terms (logistic regression coefficients)

| # | Term | Weight |
|---|---|---|
| 1 | `hour` | 4.22 |
| 2 | `hold` | 3.75 |
| 3 | `delayed` | 3.63 |
| 4 | `cancelled` | 3.33 |
| 5 | `not` | 3.16 |
| 6 | `delay` | 2.91 |
| 7 | `hr` | 2.72 |
| 8 | `bag` | 2.47 |
| 9 | `no` | 2.45 |
| 10 | `trying` | 2.21 |
| 11 | `day` | 2.15 |
| 12 | `waiting` | 2.15 |
| 13 | `customer` | 2.07 |
| 14 | `min` | 2.06 |
| 15 | `lost` | 1.93 |
| 16 | `luggage` | 1.89 |
| 17 | `late` | 1.83 |
| 18 | `phone` | 1.78 |
| 19 | `sitting` | 1.69 |
| 20 | `website` | 1.65 |

![Top churn terms](figures/top_terms_logreg.png)

These cluster into three actionable themes:

1. **Waiting** — `hour`, `hold`, `hr`, `still`, `waiting`: time-on-hold is the single strongest signal, not anger.
2. **Service failure** — `delayed`, `cancelled`, `delay`, `worst`.
3. **Lost belongings** — `bag`, `luggage`.

The practical implication is concrete: a retention team can trigger on *duration language* in a live ticket rather than waiting for explicit cancellation intent.

Strongest **retention** signals (the same model, opposite direction): `thank`, `thanks`, `great`, `awesome`, `good`, `amazing`, `love`, `dm`, `best`, `follow`

### SHAP on XGBoost (non-linear view)

`direction` is the sign of corr(feature value, SHAP value) — i.e. whether a *high* value of the feature pushes toward churn. Mean SHAP is near zero for strong features because they push different customers in opposite directions, so the mean alone would be misleading.

| Feature | Mean \|SHAP\| | Direction |
|---|---|---|
| `sent__vader_neg` | 0.4827 | churn |
| `sent__vader_compound` | 0.3646 | retain |
| `sent__upper_ratio` | 0.3157 | retain |
| `topic__2` | 0.3125 | churn |
| `topic__9` | 0.1828 | retain |
| `thanks` | 0.1685 | retain |
| `hour` | 0.1439 | churn |
| `sent__vader_pos` | 0.1426 | retain |
| `thank` | 0.1358 | retain |
| `not` | 0.1342 | churn |
| `sent__char_len` | 0.1339 | retain |
| `topic__7` | 0.1156 | retain |
| `topic__4` | 0.1102 | retain |
| `topic__6` | 0.1086 | retain |
| `cancelled` | 0.1031 | churn |

![SHAP top features](figures/top_terms_shap.png)

SHAP and the linear coefficients agree on the substance — negative sentiment intensity and waiting language dominate — which is a useful cross-check that neither is an artefact of one model family.

### LDA topics discovered

| Topic | Top words |
|---|---|
| 0 | flight, thanks, service, not, delayed, customer, time, ever |
| 1 | dfw, check, ewr, site, need, policy, place, weather |
| 2 | not, flight, cancelled, hour, no, hold, ca, time |
| 3 | flight, plane, get, no, waiting, going, gate, help |
| 4 | like, airline, too, trip, look, year, new, great |
| 5 | ticket, flying, mile, class, rebook, pay, card, credit |
| 6 | thank, please, would, dm, thanks, flight, one, follow |
| 7 | passenger, know, left, without, let, good, th, neg_wait |
| 8 | bag, lost, luggage, two, not, member, neg_call, need |
| 9 | love, best, guy, amazing, southwest, destinationdragons, see, hey |
| 10 | not, flight, problem, seat, well, thanks, would, much |
| 11 | customer, service, not, no, united, again, day, work |

### Does the model find real defection language?

Explicit defection phrases ("never flying again", "switching to", "take my business") were **never used to build the label**, so they are a clean test of whether the model learned genuine churn language or just a label artefact.

- Test-set customers using such a phrase: **15** (1.3% of test)
- Their actual churn-risk rate: **0.600** (vs 0.406 base rate)
- Model recall within this group: **1.000**

The model catches every true churner who says outright that they are leaving — evidence it learned real defection language.

## 6. Error analysis

### Missed churners (false negatives) — the expensive errors

- *(p=0.007)* @AmericanAir When I left Orlando, I was 2nd in line for standby. I land and I'm 4th. 'Priority members get first available seats'. Awesome.
- *(p=0.011)* @USAirways yes, thanks but took forever
- *(p=0.027)* @united @gg8929 Unbelievable hypocrisy!!
- *(p=0.039)* @USAirways where are my bags?
- *(p=0.041)* @united gates were DEFINITELY NOT FULL. We were parked and wheels were chocked. Customer service called it an "UNMET ARRIVAL"!! @united Flt 359 lax to EWR. Your pilot bragged about getting t

### False alarms (false positives) — the cheap errors

- *(p=0.984)* @united lost bag on next flight. Didn't have time to load during the 5 hour delay?Consequence from platinum to gold @united Conference begins in 3 hours. Up all night due to delays and still
- *(p=0.971)* @USAirways it was customer service like I have never seen before! Kudos to your organization. @USAirways couldn't be more thankful to your #orf and #dca crews on the ground and in the air to
- *(p=0.969)* @united this is why I fly @SouthwestAir ... Never have any issues @united has terrible customer service &amp; doesn't feel the need to notify its customers when their flights are delayed
- *(p=0.961)* @USAirways what is the damn delay???? @USAirways it would be nice to just pull up to the gate. Still sitting here @USAirways 1826 trying to make a connection to Punta Cana leave PHL at 9:50 
- *(p=0.961)* @united MIA-EWR #384 😄😄😄 excellent crew. EWR-IAD #3589 😡😡😡 No crew to load bags - waiting w/ door open freezing. 20 mins past departure.

### The two failure modes, quantified

| Group | n | Median chars | % multi-message | Mean VADER compound |
|---|---|---|---|---|
| All test customers | 1130 | 136 | 38.8% | +0.093 |
| True churn-risk | 459 | 140 | 38.8% | -0.155 |
| Missed churners (FN) | 69 | 129 | 27.5% | +0.237 |
| False alarms (FP) | 192 | 144 | 51.6% | -0.122 |

**Failure mode 1 — sarcasm and politeness.** This is the strongest signal in the error analysis. Missed churners score a mean VADER compound of **+0.237** — *net positive* — against **-0.155** for true churn-risk customers as a whole. The model misses them because they do not sound angry. Typical examples: "*Priority members get first available seats. Awesome.*", "*yes, thanks but took forever*", "*Unbelievable hypocrisy!!*". These are complaints delivered as sarcasm, irony or politeness, and a lexicon-based score takes `awesome`, `thanks` and `lol` at face value.

This is the clearest empirical argument in the project for contextual models. Sarcasm is precisely the phenomenon bag-of-words and lexicon sentiment cannot represent, and it is where the expensive errors concentrate. It also explains why the fine-tuned transformer is the only model that improved precision materially.

**Failure mode 2 — complaint volume without a qualifying failure.** False alarms are disproportionately multi-message: **51.6%** sent more than one message versus 38.8% of the test set overall. Customers who send several messages accumulate complaint vocabulary, and the model scores the accumulation rather than the severity.

Notably these customers are only mildly negative (mean VADER -0.122) — *less* negative than genuine churn-risk customers (-0.155), though more negative than the test set average (+0.093). So the model is not simply over-reacting to anger; it is failing to distinguish a retention-critical failure from ordinary grumbling. Two concrete cases: a customer whose complaint was *resolved* ("*worked out after all. Thanks for your immediate reply!!*") is still flagged, and so is a customer who was purely complimentary about recovery ("*Kudos to your organization*").

That points at a real improvement: weight the *most recent* message more heavily so that successful service recovery lowers the risk score. With a median of one message per customer this dataset cannot support it, but it is the first thing to build on richer data.

Message length, by contrast, does **not** separate the error classes (median 129 / 144 / 136 characters for FN / FP / all) and is not a useful diagnostic here.

## 7. Track B — what structured data alone achieves

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|---|---|---|
| Telco LogReg (structured) | 0.744 | 0.540 | **0.626** | 0.845 | 0.659 | 0.763 |
| Telco XGBoost (structured) | 0.769 | 0.498 | **0.604** | 0.817 | 0.614 | 0.732 |

![Track B ROC](figures/roc_curves_track_b.png)

Telco carries a **real, observed** churn label but no text. It shows what a conventional churn model achieves from what customers *do* — tenure, contract type, billing, usage.

> **Comparison rule.** Track A and Track B are different populations, industries and labels. They are never merged or averaged. The comparison below is qualitative context, not a controlled experiment.

Text models reach F1 0.777 on the text track while structured-only models reach F1 0.626 on the tabular track. Both are consistent with the proposal's thesis that text carries strong churn signal, but proving it rigorously needs one population with both text and outcomes — precisely the dataset that does not publicly exist.

Note that the structured models still achieve respectable ROC-AUC. The argument for text is not that structured data fails; it is that text explains **why** a customer is leaving and arrives **earlier**.

## 8. Conclusions

1. **Customer text carries substantial churn-risk signal.** A plain bag-of-words model already reaches ROC-AUC 0.852.
2. **Each layer of text understanding adds measurable value**, and the gain shows up in ranking quality (PR-AUC) before it shows up in F1.
3. **Contextual embeddings are worth their cost only at the top end** — fine-tuned DistilBERT is the only model to improve precision materially, lifting F1 to 0.777.
4. **The output is actionable, not just a score.** The models name waiting language, service failure and lost luggage as the drivers.
5. **The honest limitation is the label.** Track A predicts churn *risk* via a proxy; no public dataset pairs real text with real churn outcomes.

## 9. Limitations and future work

**Limitations**

- The Track A label is a proxy for churn, not observed churn.
- The 8-day collection window is too short to observe churn in principle.
- One industry (US airlines), one channel (public Twitter), English only. Public tweets are performative and differ from private support tickets.
- Customers average under two messages, so sentiment *trajectory* over time could not be modelled — a signal the proposal anticipated.

**Future work**

- Acquire a proprietary dataset pairing support transcripts with real churn outcomes — the single change that would most strengthen this work.
- Aspect-based sentiment to separate billing complaints from service complaints.
- Real-time scoring on live chats, with the threshold set by the actual cost ratio of a retention offer versus a lost customer.
- Multilingual feedback, and calibration analysis so predicted probabilities can drive spend decisions directly.

---

*Generated by `src/report.py` from `reports/results.json`. Reproduce with `python scripts/run_pipeline.py && python scripts/make_report.py`.*