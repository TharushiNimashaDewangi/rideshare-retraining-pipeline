"""
label_formula.py
─────────────────────────────────────────────────────────────
Proxy trust label for new training candidates.

No independently observed trust outcome exists in this system:
Firestore holds only a user's behavioural fields. The pipeline
therefore labels each new record with the SAME weighted formula that
labelled the original dataset (trust_model_v2.0.ipynb, Cell 2):

    r = (avg_rating - 1) / 4
    t = log(1 + completed_trips)  / log(1 + 500)
    a = log(1 + account_age_days) / log(1 + 1095)
    c = clip(1 - complaint_count / 10, 0, 1)
    score = 0.30 r + 0.20 t + 0.20 (1 - cancellation_rate)
          + 0.15 (sentiment_score + 1) / 2 + 0.10 c + 0.05 a
    label = 1 if score >= 0.5 else 0

The only difference from the dataset generator is that no random
noise is added, because noise models measurement error in synthetic
data and has no meaning for a real record.

Version 1 of this file used weights recovered by regression and
linear (not logarithmic) scaling; it disagreed with the dataset's own
formula on about 8% of records. Version 2 (this file) uses the
generator's formula exactly.

Limitation (state this in the thesis): the label is a deterministic
function of the same fields the model sees, so retraining on these
records teaches the model nothing the formula does not already say.
The pipeline demonstrates the continuous-learning mechanism
(capture, validate, retrain, compare, version, deploy); learning from
real outcomes would need an observed label, such as a verified
incident report or a completed-ride dispute.

acceptance_rate is accepted for interface compatibility but is not
part of the formula, exactly as in the original dataset.
─────────────────────────────────────────────────────────────
"""
import numpy as np

LABEL_THRESHOLD = 0.5


def compute_proxy_trust_score(avg_rating, completed_trips, cancellation_rate,
                              sentiment_score, complaint_count,
                              account_age_days, acceptance_rate=None):
    avg_rating        = np.asarray(avg_rating, dtype=float)
    completed_trips   = np.asarray(completed_trips, dtype=float)
    cancellation_rate = np.asarray(cancellation_rate, dtype=float)
    sentiment_score   = np.asarray(sentiment_score, dtype=float)
    complaint_count   = np.asarray(complaint_count, dtype=float)
    account_age_days  = np.asarray(account_age_days, dtype=float)

    r = (avg_rating - 1) / 4
    t = np.log1p(completed_trips) / np.log1p(500)
    a = np.log1p(account_age_days) / np.log1p(1095)
    c = np.clip(1 - complaint_count / 10, 0, 1)

    score = (0.30 * r +
             0.20 * t +
             0.20 * (1 - cancellation_rate) +
             0.15 * ((sentiment_score + 1) / 2) +
             0.10 * c +
             0.05 * a)
    return np.clip(score, 0, 1)


def derive_trust_label(avg_rating, completed_trips, cancellation_rate,
                       sentiment_score, complaint_count,
                       account_age_days, acceptance_rate=None,
                       threshold: float = LABEL_THRESHOLD):
    """Returns (labels, scores)."""
    score = compute_proxy_trust_score(avg_rating, completed_trips, cancellation_rate,
                                      sentiment_score, complaint_count,
                                      account_age_days, acceptance_rate)
    return (score >= threshold).astype(int), score
