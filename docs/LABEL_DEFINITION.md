# The churn label: what it is, and what it is not

This is the most important methodological document in the project. Read it
before quoting any number from the results.

## The problem we ran into

The project proposal assumed a dataset containing **both** real customer text
**and** a real churn outcome. No such public dataset was reachable:

| Dataset | Real customer text | Real churn outcome | Status |
|---|---|---|---|
| Twitter US Airline Sentiment | Yes — 14,640 tweets | **No** | Used (Track A) |
| IBM Telco Customer Churn | **No** — structured only | Yes — 26.5% churn | Used (Track B) |
| CFPB Consumer Complaints | Yes — narratives | Partly (`consumer_disputed`) | Unreachable: the CFPB API blocks this network (HTTP 403), and every HuggingFace mirror had dropped the outcome column |

Rather than fabricate the missing half, the project runs **two tracks** and
reports them side by side.

## Track A — the churn-risk proxy label (airline tweets)

Because the tweets carry no churn outcome, we construct a **churn-risk proxy**.

> A customer is labelled `churn_risk = 1` if and only if
> **(a)** *every* message they sent carries a `negative` sentiment annotation, **and**
> **(b)** at least one of those messages is attributed to a **retention-critical
> service failure**.

Retention-critical reasons — failures that break the core service promise (you
did not get where you were going, on time, with your belongings) or the recovery
of it:

`Customer Service Issue`, `Cancelled Flight`, `Late Flight`, `Lost Luggage`,
`Damaged Luggage`, `Flight Booking Problems`

Deliberately **excluded** as irritants rather than defection drivers:
`Bad Flight`, `Flight Attendant Complaints`, `longlines`, `Can't Tell`.

Annotations with sentiment confidence below **0.60** are dropped rather than
silently mislabelled, which removes 77 of 7,701 customers.

Resulting prevalence: **40.6%** of 7,529 customers after cleaning.

### Why this is not circular

The label comes from **CrowdFlower's independent human annotations**, not from a
keyword rule applied to the text. A keyword-derived label (e.g. "contains the
word *cancel*") would make the task circular: the model would simply relearn the
rule. Human annotation of text is the standard supervision signal in NLP, and
the annotators labelled *sentiment* and *failure reason*, not churn.

### Leakage discipline, enforced in code

The annotation columns are the label source and can never be model inputs.
`src/data.py` names them in `LABEL_SOURCE_COLUMNS` and `feature_frame()` strips
them along with the intermediate audit columns, leaving only
`customer_id`, `airline`, `text`, `churn_risk`. VADER sentiment *is* permitted as
a feature because it is computed from the text itself, not from the annotations.

Splits are made **at the customer level**, so no customer's messages appear in
both train and test.

### An honest check that the model learned real language

`DEFECTION_MARKERS` in `src/features.py` lists explicit defection phrases
("never flying again", "switching to", "take my business"). These were **never
used to build the label**. On the test set, 15 customers used such a phrase; the
model flagged **100% of the true churners among them**. That is evidence the
model learned genuine defection language rather than a label artefact.

### What this label is NOT

- It is **not observed churn**. Nobody in this dataset was tracked to see whether
  they actually stopped flying.
- The 8-day collection window (16–24 Feb 2015) is far too short to observe
  churn even in principle.
- It measures **sustained negative experience driven by a service failure** —
  a well-established *antecedent* of churn, not churn itself.

Every headline number for Track A should be read as *"predicting churn **risk**
from text"*, never as *"predicting churn"*.

## Track B — the real churn label (Telco)

IBM Telco carries a genuine, observed `Churn` outcome (26.5% positive) but no
text at all. It is the control condition: it shows what a conventional churn
model achieves using only what customers **do** (tenure, contract, billing,
usage).

## Comparing the tracks — the one rule

Track A and Track B are **different populations, different industries and
different labels**. They are never merged, averaged, or presented as a single
number.

They support a *qualitative* comparison only: text-based models reach
F1 ≈ 0.78 on the text track while structured-only models reach F1 ≈ 0.63 on the
tabular track. This is consistent with the proposal's thesis that text carries
strong churn signal, but it is **not a controlled experiment** — proving that
claim rigorously would require one population with both text and outcomes, which
is exactly the dataset that does not publicly exist.
