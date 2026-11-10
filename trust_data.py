"""
trust_data.py
─────────────────────────────────────────────────────────────
Base dataset, features and split for the Trust Prediction Model,
shared by the retraining pipeline.

Everything here is copied from trust_model_v2.0.ipynb so that the
pipeline works with exactly the data the production model
(trust-v2.0) was trained and tested on:

  * generate_trust_dataset()  -- Cell 2, unchanged (seed 42, 20,000 rows)
  * build_trust_features()    -- Cell 4, same 13 features in the same
                                 order as rideshare_api/main.py
  * base_split()              -- Cell 4, the same stratified 60/20/20
                                 split (12,000 / 4,000 / 4,000)

The 4,000-record test split is the pipeline's GOLDEN TEST SET. It is
never used for training, so every retrained model is compared with
the production model on records neither has seen. Because the
dataset is regenerated from a fixed seed, the golden set is identical
on every run and on every machine; the pipeline verifies this with a
checksum before it trains anything.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
N_ROWS = 20000

BASE_FEATURES = [
    "avg_rating", "completed_trips", "cancellation_rate",
    "sentiment_score", "complaint_count", "account_age_days", "acceptance_rate",
]
ENGINEERED_FEATURES = BASE_FEATURES + [
    "log_trips", "log_age", "log_complaints",
    "rating_x_acceptance", "cancel_x_complaints", "sentiment_x_rating",
]
TARGET = "trust_label"
COUNT_FEATURES = ("completed_trips", "complaint_count", "account_age_days")

# SHA-256 of the golden test set's base features and labels (see
# golden_fingerprint). Guards against a silent change in the generated
# data, for example after a library upgrade.
EXPECTED_GOLDEN_FINGERPRINT = "53272d8c2c7768228b2bf2f02f707895b49861ad5f219c45649a2b4d740c4b88"


def generate_trust_dataset(n: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Unchanged from trust_model_v2.0.ipynb, Cell 2."""
    np.random.seed(seed)

    n_reliable = int(n * 0.55)
    n_unreliable = n - n_reliable

    reliable = pd.DataFrame({
        "avg_rating":        np.clip(np.random.normal(4.4, 0.4, n_reliable), 1, 5),
        "completed_trips":   np.random.randint(20, 500, n_reliable),
        "cancellation_rate": np.clip(np.random.beta(1, 10, n_reliable), 0, 1),
        "sentiment_score":   np.clip(np.random.normal(0.5, 0.3, n_reliable), -1, 1),
        "complaint_count":   np.random.poisson(0.5, n_reliable),
        "account_age_days":  np.random.randint(100, 1095, n_reliable),
        "acceptance_rate":   np.clip(np.random.beta(7, 2, n_reliable), 0, 1),
    })
    unreliable = pd.DataFrame({
        "avg_rating":        np.clip(np.random.normal(2.8, 0.7, n_unreliable), 1, 5),
        "completed_trips":   np.random.randint(0, 80, n_unreliable),
        "cancellation_rate": np.clip(np.random.beta(4, 4, n_unreliable), 0, 1),
        "sentiment_score":   np.clip(np.random.normal(-0.1, 0.5, n_unreliable), -1, 1),
        "complaint_count":   np.random.poisson(3.5, n_unreliable),
        "account_age_days":  np.random.randint(1, 300, n_unreliable),
        "acceptance_rate":   np.clip(np.random.beta(2, 4, n_unreliable), 0, 1),
    })

    df = (pd.concat([reliable, unreliable], ignore_index=True)
            .sample(frac=1, random_state=seed).reset_index(drop=True))

    r = (df["avg_rating"] - 1) / 4
    t = np.log1p(df["completed_trips"]) / np.log1p(500)
    a = np.log1p(df["account_age_days"]) / np.log1p(1095)
    c = np.clip(1 - df["complaint_count"] / 10, 0, 1)

    df["trust_score"] = np.clip(
        0.30 * r +
        0.20 * t +
        0.20 * (1 - df["cancellation_rate"]) +
        0.15 * ((df["sentiment_score"] + 1) / 2) +
        0.10 * c +
        0.05 * a +
        np.random.normal(0, 0.04, n),
        0, 1)
    df["trust_label"] = (df["trust_score"] >= 0.5).astype(int)
    return df


def build_trust_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    The 13 model features, in training order (notebook Cell 4 / API).

    The three count columns are kept as integers, as in the notebook.
    This matters for exact reproducibility: SMOTE preserves column
    types, so synthetic rows get whole-number counts only when these
    columns are integer.
    """
    f = df[BASE_FEATURES].copy()
    for col in BASE_FEATURES:
        f[col] = f[col].astype("int64" if col in COUNT_FEATURES else "float64")
    f["log_trips"]           = np.log1p(f["completed_trips"])
    f["log_age"]             = np.log1p(f["account_age_days"])
    f["log_complaints"]      = np.log1p(f["complaint_count"])
    f["rating_x_acceptance"] = f["avg_rating"] * f["acceptance_rate"]
    f["cancel_x_complaints"] = f["cancellation_rate"] * f["complaint_count"]
    f["sentiment_x_rating"]  = f["sentiment_score"] * f["avg_rating"]
    return f[ENGINEERED_FEATURES]


def base_split(df: pd.DataFrame):
    """
    The notebook's stratified 60/20/20 split, by row index.
    Returns (train_idx, val_idx, golden_test_idx).
    """
    idx = df.index.to_numpy()
    y = df[TARGET]
    temp_idx, test_idx = train_test_split(idx, test_size=0.20, random_state=SEED, stratify=y)
    train_idx, val_idx = train_test_split(temp_idx, test_size=0.25, random_state=SEED,
                                          stratify=y.loc[temp_idx])
    return train_idx, val_idx, test_idx


def golden_fingerprint(golden_df: pd.DataFrame) -> str:
    payload = golden_df[BASE_FEATURES + [TARGET]].round(6).to_csv(index=True).encode()
    return hashlib.sha256(payload).hexdigest()


def load_base_data():
    """Returns (train_df, golden_df): 12,000 training rows and the 4,000-row golden test set."""
    df = generate_trust_dataset()
    train_idx, _val_idx, test_idx = base_split(df)
    return df.loc[train_idx].copy(), df.loc[test_idx].copy()
