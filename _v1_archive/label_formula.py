"""
label_formula.py
─────────────────────────────────────────────────────────────
Reconstructed proxy trust-label formula for the continuous
retraining pipeline.

Why this exists
----------------
The original 5,000-row training dataset's `trust_label` column is
exactly `1 if trust_score >= 0.5 else 0` (verified: 100% agreement).
`trust_score` itself was built from a hand-crafted weighted composite
of the 7 raw behavioural features -- confirmed by fitting a linear
regression of trust_score against normalised features on the real
dataset (R^2 = 0.952). The recovered weights land close to what
"model explanation special.pdf" already documents for this project
(30% avg_rating stated vs. 33.2% recovered; 20% cancellation_rate
stated vs. 23.0% recovered), so the weights below use the DOCUMENTED
figures for those two features and the REGRESSION-RECOVERED relative
proportions for the remaining five.

No real, independently-observed ground-truth trust label exists
anywhere in this system today -- Firestore stores only the 7 raw
behavioural fields plus the live model's own trust_score prediction,
never anything reflecting a verified incident or report. Labelling
new production data with the live model's own prediction would be
circular (the model would just learn to agree with itself more).
This module instead reapplies the SAME reconstructed weighted formula
the original dataset used, computed fresh from each record's raw
behavioural fields, independent of any model prediction.

DISCLOSED LIMITATION: this is a proxy label, not a verified ground
truth. Documented here as a named limitation / future-work item -- a
"report this user" feature producing genuinely observed labels would
be the natural real-world replacement. See retraining_pipeline/README.md
for the full discussion (worth citing directly in the thesis limitations
section).

Recovered weight breakdown (of 1.0 total):
    avg_rating          0.30  (documented: 30%)
    cancellation_rate   0.20  (documented: 20%, "goodness" = 1 - rate)
    sentiment_score      0.19  (regression-recovered proportion)
    completed_trips      0.14  (regression-recovered proportion)
    complaint_count      0.13  (regression-recovered proportion, "goodness")
    account_age_days    0.03  (regression-recovered proportion)
    acceptance_rate      0.01  (regression recovered ~0.2% -- genuinely
                                negligible in the original label formula
                                despite being a stated base feature; kept
                                at a small nonzero value rather than
                                dropped, so the formula still responds to
                                it at all -- worth flagging as a finding:
                                acceptance_rate's predictive value in the
                                trust MODEL comes almost entirely through
                                the rating_x_acceptance interaction term,
                                not from acceptance_rate alone)
─────────────────────────────────────────────────────────────
"""

import numpy as np

WEIGHTS = {
    "avg_rating":        0.30,
    "cancellation_rate": 0.20,
    "sentiment_score":   0.19,
    "completed_trips":   0.14,
    "complaint_count":   0.13,
    "account_age_days":  0.03,
    "acceptance_rate":   0.01,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "label_formula weights must sum to 1.0"


def compute_proxy_trust_score(avg_rating, completed_trips, cancellation_rate,
                               sentiment_score, complaint_count,
                               account_age_days, acceptance_rate):
    """
    Reapply the reconstructed weighted composite formula to a record's
    raw behavioural fields, returning a continuous proxy trust score in
    [0, 1]. Every argument may be a scalar or an array/Series of equal
    length (fully vectorised with numpy).
    """
    avg_rating         = np.asarray(avg_rating, dtype=float)
    completed_trips    = np.asarray(completed_trips, dtype=float)
    cancellation_rate  = np.asarray(cancellation_rate, dtype=float)
    sentiment_score     = np.asarray(sentiment_score, dtype=float)
    complaint_count     = np.asarray(complaint_count, dtype=float)
    account_age_days   = np.asarray(account_age_days, dtype=float)
    acceptance_rate     = np.asarray(acceptance_rate, dtype=float)

    n_rating        = np.clip((avg_rating - 1.0) / 4.0, 0.0, 1.0)
    n_trips         = np.clip(completed_trips / 100.0, 0.0, 1.0)
    n_cancel_good   = np.clip(1.0 - cancellation_rate, 0.0, 1.0)
    n_sentiment     = np.clip((sentiment_score + 1.0) / 2.0, 0.0, 1.0)
    n_complaints_ok = np.clip(1.0 - complaint_count / 10.0, 0.0, 1.0)
    n_age           = np.clip(account_age_days / 365.0, 0.0, 1.0)
    n_acceptance    = np.clip(acceptance_rate, 0.0, 1.0)

    score = (
        WEIGHTS["avg_rating"]        * n_rating +
        WEIGHTS["completed_trips"]   * n_trips +
        WEIGHTS["cancellation_rate"] * n_cancel_good +
        WEIGHTS["sentiment_score"]   * n_sentiment +
        WEIGHTS["complaint_count"]   * n_complaints_ok +
        WEIGHTS["account_age_days"]  * n_age +
        WEIGHTS["acceptance_rate"]   * n_acceptance
    )
    return np.clip(score, 0.0, 1.0)


def derive_trust_label(avg_rating, completed_trips, cancellation_rate,
                        sentiment_score, complaint_count,
                        account_age_days, acceptance_rate, threshold=0.5):
    """
    Threshold the proxy score into a binary trust_label (1 = trustworthy).
    Returns (labels, scores) -- both numpy arrays if inputs were array-like,
    both scalars if inputs were scalars.
    """
    score = compute_proxy_trust_score(
        avg_rating, completed_trips, cancellation_rate, sentiment_score,
        complaint_count, account_age_days, acceptance_rate,
    )
    label = (score >= threshold).astype(int)
    return label, score
