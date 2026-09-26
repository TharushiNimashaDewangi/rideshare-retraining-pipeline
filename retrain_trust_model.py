"""
retrain_trust_model.py
─────────────────────────────────────────────────────────────
Continuous retraining pipeline for the Trust Prediction Model.

Implements all 9 stages required by the project's Continuous Learning
Pipeline specification:
  1. Export      -- pull unconsumed training_candidates from Firestore
  2. Filter       -- data-quality gate (ranges, duplicates, missing fields)
  3. Feature eng. -- build_trust_features(), copied verbatim from main.py
  4. Label        -- derive a proxy trust_label (see label_formula.py)
  5. Retrain      -- combine with the original dataset, RandomizedSearchCV
                     hyperparameter tuning + 5-fold cross-validation
  6. Evaluate     -- accuracy/precision/recall/F1/ROC-AUC/confusion matrix
                     on a FIXED, held-out golden test set
  7. Version      -- save the new model under models_versions/, timestamped
  8. Compare      -- evaluate current production model on the SAME golden
                     test set
  9. Deploy       -- promote only if the new model does not regress

Ground-truth labels: no real, independently-observed trust label exists
anywhere in this system (Firestore stores only raw behavioural fields
and the live model's own prediction). This pipeline derives a proxy
label using the SAME reconstructed weighted formula the original
dataset's own trust_label was built from -- see label_formula.py for
the full derivation and the disclosed limitation this represents.

Not run inline from the FastAPI request path. Retraining is a
multi-second-to-minute batch job, unsuited to Cloud Run's
request/response model -- run this manually, or wire `--check` /
`--run` to a scheduler (e.g. Cloud Scheduler -> Cloud Run Job) later.

Usage
-----
    python3 retrain_trust_model.py --check
        Report how many unconsumed training candidates exist and exit.

    python3 retrain_trust_model.py --run
        Run the full pipeline IF >= 100 unconsumed candidates exist.

    python3 retrain_trust_model.py --run --force
        Run the full pipeline regardless of the 100-record trigger
        (useful for testing / demonstrating the pipeline mechanics).

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import firebase_admin
from firebase_admin import credentials, firestore
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_formula import derive_trust_label  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger("retrain_trust_model")

RANDOM_STATE = 42
MIN_NEW_RECORDS = 100
TOLERANCE = 0.005  # a new model may be up to this much worse and still be promoted
N_CV_FOLDS = 5
N_SEARCH_ITER = 15

PIPELINE_DIR = Path(__file__).resolve().parent
GOLDEN_TEST_PATH = PIPELINE_DIR / "golden_test_set.csv"
GOLDEN_INDEX_PATH = PIPELINE_DIR / "golden_test_indices.json"
STATE_PATH = PIPELINE_DIR / "pipeline_state.json"
VERSIONS_DIR = PIPELINE_DIR / "models_versions"
VERSIONS_DIR.mkdir(exist_ok=True)

_RP_ROOT = PIPELINE_DIR.parent
ORIGINAL_DATASET_PATH_DEFAULT = _RP_ROOT / "Colab implementation" / "InteractiveSheet_2026-04-30_04_15_32.xlsx"
PRODUCTION_MODEL_PATH_DEFAULT = _RP_ROOT / "rideshare_api" / "models" / "trust_model_xgb.pkl"
PRODUCTION_SCALER_PATH_DEFAULT = _RP_ROOT / "rideshare_api" / "models" / "trust_scaler.pkl"
SERVICE_ACCOUNT_PATH_DEFAULT = _RP_ROOT / "rideshare_api" / "serviceAccountKey.json"


# ════════════════════════════════════════════════════════════════
# Feature engineering -- copied verbatim from rideshare_api/main.py's
# build_trust_features(), same convention already used in both
# federated_learning scripts, so retrained models see exactly the
# same 13 features, same order, as production.
# ════════════════════════════════════════════════════════════════
def build_trust_features(df: pd.DataFrame) -> np.ndarray:
    avg_rating        = df["avg_rating"].to_numpy(dtype=float)
    completed_trips   = df["completed_trips"].to_numpy(dtype=float)
    cancellation_rate = df["cancellation_rate"].to_numpy(dtype=float)
    sentiment_score    = df["sentiment_score"].to_numpy(dtype=float)
    complaint_count    = df["complaint_count"].to_numpy(dtype=float)
    account_age_days  = df["account_age_days"].to_numpy(dtype=float)
    acceptance_rate    = df["acceptance_rate"].to_numpy(dtype=float)

    log_trips           = np.log1p(completed_trips)
    log_age              = np.log1p(account_age_days)
    log_complaints       = np.log1p(complaint_count)
    rating_x_acceptance  = avg_rating * acceptance_rate
    cancel_x_complaints  = cancellation_rate * complaint_count
    sentiment_x_rating    = sentiment_score * avg_rating

    return np.column_stack([
        avg_rating, completed_trips, cancellation_rate,
        sentiment_score, complaint_count, account_age_days, acceptance_rate,
        log_trips, log_age, log_complaints,
        rating_x_acceptance, cancel_x_complaints, sentiment_x_rating,
    ])


def connect_firestore(service_account_path: Path):
    if not service_account_path.exists():
        log.warning("serviceAccountKey.json not found at %s — Firestore export "
                     "disabled for this run.", service_account_path)
        return None
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(str(service_account_path))
            firebase_admin.initialize_app(cred)
        return firestore.client()
    except Exception as e:
        log.warning("Firestore connection failed: %s", e)
        return None


def load_pipeline_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"current_version": 0, "last_retrain_at": None, "history": []}


def save_pipeline_state(state: dict):
    STATE_PATH.write_text(json.dumps(state, indent=2, default=str))


def get_golden_test_and_original_train(full_df: pd.DataFrame):
    """
    Stage 0 (implicit): the golden test set is carved out ONCE and
    persisted to disk so it never changes across future retrains, no
    matter how much new data accumulates -- this is what makes
    "new model vs. current model" comparisons meaningful over time.

    Reconstructed by ORIGINAL ROW INDEX, not by matching row content --
    a content-based anti-join after a CSV round-trip is fragile (float
    columns can lose enough precision in serialisation that an "exact
    match" silently fails for most rows, which would make the "original
    training portion" balloon back up toward the full dataset instead of
    excluding the golden rows). Assumes the original dataset file's row
    order never changes between runs, which holds for a static dataset.
    """
    if GOLDEN_TEST_PATH.exists() and GOLDEN_INDEX_PATH.exists():
        log.info("Golden test set already exists at %s — reusing (never regenerated).",
                  GOLDEN_TEST_PATH)
        golden_test_df = pd.read_csv(GOLDEN_TEST_PATH)
        golden_indices = json.loads(GOLDEN_INDEX_PATH.read_text())
        valid_indices = [i for i in golden_indices if i in full_df.index]
        original_train_df = full_df.drop(index=valid_indices).reset_index(drop=True)
    else:
        log.info("No golden test set found — carving one out now (one-time, permanent).")
        train_idx, test_idx = train_test_split(
            full_df.index.to_numpy(), test_size=0.2, random_state=RANDOM_STATE,
            stratify=full_df["trust_label"],
        )
        golden_test_df = full_df.loc[test_idx].reset_index(drop=True)
        original_train_df = full_df.loc[train_idx].reset_index(drop=True)
        golden_test_df.to_csv(GOLDEN_TEST_PATH, index=False)
        GOLDEN_INDEX_PATH.write_text(json.dumps(sorted(int(i) for i in test_idx)))
        log.info("Golden test set saved: %d rows -> %s", len(golden_test_df), GOLDEN_TEST_PATH)

    return golden_test_df.reset_index(drop=True), original_train_df.reset_index(drop=True)


def export_new_candidates(db) -> pd.DataFrame:
    """Stage 1: export every training_candidates document not yet
    consumed by a prior successful retrain run."""
    if db is None:
        return pd.DataFrame()
    docs = list(db.collection("training_candidates").where("consumed", "==", False).stream())
    rows = []
    for d in docs:
        row = d.to_dict()
        row["_doc_id"] = d.id
        rows.append(row)
    log.info("Exported %d unconsumed training candidate(s) from Firestore.", len(rows))
    return pd.DataFrame(rows)


REQUIRED_RANGES = {
    "avg_rating":        (1.0, 5.0),
    "cancellation_rate": (0.0, 1.0),
    "sentiment_score":    (-1.0, 1.0),
    "acceptance_rate":    (0.0, 1.0),
}
REQUIRED_COLUMNS = [
    "user_id", "ride_id", "avg_rating", "completed_trips", "cancellation_rate",
    "sentiment_score", "complaint_count", "account_age_days", "acceptance_rate",
]


def filter_and_validate(df: pd.DataFrame):
    """Stage 2: data-quality gate. Drops rows with missing required
    fields, out-of-range values, duplicate ride_ids, or too little
    account history to be a meaningful signal. Returns (clean_df, report)."""
    n0 = len(df)
    if df.empty:
        return df, {"input_rows": 0, "dropped": {}, "output_rows": 0}

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        log.warning("Candidate batch missing column(s) entirely: %s", missing_cols)
        return pd.DataFrame(), {"input_rows": n0, "dropped": {"missing_columns": n0}, "output_rows": 0}

    dropped = {}
    df = df.dropna(subset=REQUIRED_COLUMNS)
    dropped["missing_values"] = n0 - len(df)

    for col, (lo, hi) in REQUIRED_RANGES.items():
        before = len(df)
        df = df[(df[col] >= lo) & (df[col] <= hi)]
        dropped[f"out_of_range_{col}"] = before - len(df)

    before = len(df)
    df = df[df["completed_trips"] >= 1]
    dropped["insufficient_history"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=["ride_id"], keep="last")
    dropped["duplicate_ride_id"] = before - len(df)

    return df.reset_index(drop=True), {"input_rows": n0, "dropped": dropped, "output_rows": len(df)}


def mark_consumed(db, doc_ids: list[str]):
    """Flip `consumed` on exported candidates so the next run's export
    doesn't re-pull the same rows. Only called after a successful
    retrain, so a failed run can safely be re-attempted."""
    if db is None or not doc_ids:
        return
    batch = db.batch()
    for doc_id in doc_ids:
        batch.update(db.collection("training_candidates").document(doc_id), {"consumed": True})
    batch.commit()
    log.info("Marked %d training candidate(s) as consumed.", len(doc_ids))


def evaluate(model, scaler, X_raw: np.ndarray, y_true: np.ndarray) -> dict:
    X_scaled = scaler.transform(X_raw)
    y_pred = model.predict(X_scaled)
    y_proba = model.predict_proba(X_scaled)[:, 1]
    return {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Report unconsumed candidate count and exit")
    ap.add_argument("--run", action="store_true", help="Run the full pipeline")
    ap.add_argument("--force", action="store_true", help="Ignore the MIN_NEW_RECORDS trigger")
    ap.add_argument("--data", default=str(ORIGINAL_DATASET_PATH_DEFAULT))
    ap.add_argument("--production-model", default=str(PRODUCTION_MODEL_PATH_DEFAULT))
    ap.add_argument("--production-scaler", default=str(PRODUCTION_SCALER_PATH_DEFAULT))
    ap.add_argument("--service-account", default=str(SERVICE_ACCOUNT_PATH_DEFAULT))
    args = ap.parse_args()

    fh = logging.FileHandler(PIPELINE_DIR / "retrain_trust_model.log", mode="a")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s"))
    log.addHandler(fh)
    log.info("=" * 70)
    log.info("Retraining pipeline invoked at %s (args: %s)",
              datetime.now(timezone.utc).isoformat(), vars(args))

    db = connect_firestore(Path(args.service_account))
    state = load_pipeline_state()

    # ── Stage 1: export ──────────────────────────────────────────
    raw_candidates = export_new_candidates(db)
    n_new = len(raw_candidates)

    if args.check:
        msg = f"{n_new} unconsumed training candidate(s) available (trigger threshold: {MIN_NEW_RECORDS})"
        log.info(msg)
        print(msg)
        return

    if not args.run:
        print("Nothing to do — pass --check or --run.")
        return

    if n_new < MIN_NEW_RECORDS and not args.force:
        msg = (f"Only {n_new} new candidate(s), below the {MIN_NEW_RECORDS}-record trigger. "
               f"Skipping retrain. Pass --force to retrain anyway.")
        log.info(msg)
        print(msg)
        return

    # ── Stage 2: filter / validate ──────────────────────────────
    clean_candidates, filter_report = filter_and_validate(raw_candidates)
    log.info("Filter report: %s", filter_report)
    if clean_candidates.empty:
        msg = "No valid candidates survived filtering — aborting retrain."
        log.warning(msg)
        print(msg)
        return

    # ── golden test set + original training portion ────────────
    full_original_df = pd.read_excel(args.data)
    golden_test_df, original_train_df = get_golden_test_and_original_train(full_original_df)

    # ── Stage 3+4: feature engineering + proxy label derivation ─
    new_labels, new_scores = derive_trust_label(
        clean_candidates["avg_rating"], clean_candidates["completed_trips"],
        clean_candidates["cancellation_rate"], clean_candidates["sentiment_score"],
        clean_candidates["complaint_count"], clean_candidates["account_age_days"],
        clean_candidates["acceptance_rate"],
    )
    clean_candidates = clean_candidates.copy()
    clean_candidates["trust_label"] = new_labels
    clean_candidates["trust_score"] = new_scores
    log.info("Derived proxy labels for %d new candidate(s): positive rate %.3f",
              len(clean_candidates), float(np.mean(new_labels)))

    combined_df = pd.concat([original_train_df, clean_candidates], ignore_index=True, sort=False)
    X_train_raw = build_trust_features(combined_df)
    y_train = combined_df["trust_label"].to_numpy(dtype=int)

    X_golden_raw = build_trust_features(golden_test_df)
    y_golden = golden_test_df["trust_label"].to_numpy(dtype=int)

    # ── Stage 5 retrain: scaler + CV hyperparameter tuning ──────
    scaler = RobustScaler().fit(X_train_raw)
    X_train_scaled = scaler.transform(X_train_raw)

    pos_weight = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0)
    param_dist = {
        "n_estimators":     [100, 150, 200, 300],
        "max_depth":        [3, 4, 5, 6],
        "learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "subsample":        [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "scale_pos_weight": [1.0, pos_weight],
    }
    base_model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        # n_jobs=1 (not -1): on macOS + Python 3.13, joblib's multiprocessing
        # backend spawning parallel worker processes for CV triggers a
        # benign-but-noisy "ResourceTracker ChildProcessError" at interpreter
        # shutdown. The dataset here is small (a few thousand rows), so
        # running the search single-process costs a few extra seconds, not
        # minutes, and removes the noise entirely.
        base_model, param_distributions=param_dist, n_iter=N_SEARCH_ITER,
        scoring="roc_auc", cv=cv, random_state=RANDOM_STATE, n_jobs=1, verbose=0,
    )
    log.info("Running RandomizedSearchCV (%d iters, %d-fold CV, scoring=roc_auc) on %d rows...",
              N_SEARCH_ITER, N_CV_FOLDS, len(X_train_scaled))
    search.fit(X_train_scaled, y_train)
    new_model = search.best_estimator_
    log.info("Best CV ROC-AUC: %.4f | best params: %s", search.best_score_, search.best_params_)

    # ── Stage 6 evaluate on the fixed golden test set ───────────
    new_metrics = evaluate(new_model, scaler, X_golden_raw, y_golden)
    log.info("New model metrics (golden test set): %s", new_metrics)

    # ── Stage 8 compare: current production model, same golden set ──
    current_model = joblib.load(args.production_model)
    current_scaler = joblib.load(args.production_scaler)
    current_metrics = evaluate(current_model, current_scaler, X_golden_raw, y_golden)
    log.info("Current production model metrics (golden test set): %s", current_metrics)

    promote = (
        new_metrics["roc_auc"] >= current_metrics["roc_auc"] - TOLERANCE and
        new_metrics["f1"]      >= current_metrics["f1"] - TOLERANCE
    )

    # ── Stage 7 version: always save the new candidate model ────
    state["current_version"] = state.get("current_version", 0) + 1
    version = state["current_version"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_path = VERSIONS_DIR / f"trust_model_xgb_v{version}_{timestamp}.pkl"
    scaler_path = VERSIONS_DIR / f"trust_scaler_v{version}_{timestamp}.pkl"
    joblib.dump(new_model, model_path)
    joblib.dump(scaler, scaler_path)

    run_record = {
        "version": version,
        "timestamp": timestamp,
        "n_new_candidates_used": len(clean_candidates),
        "n_total_training_rows": len(combined_df),
        "filter_report": filter_report,
        "best_cv_roc_auc": round(float(search.best_score_), 4),
        "best_params": search.best_params_,
        "new_model_metrics": new_metrics,
        "current_model_metrics": current_metrics,
        "promoted": bool(promote),
        "model_version_path": str(model_path),
        "scaler_version_path": str(scaler_path),
    }

    # ── Stage 9 deploy-if-better ─────────────────────────────────
    if promote:
        backup_model_path = VERSIONS_DIR / f"trust_model_xgb_PREVIOUS_before_v{version}.pkl"
        backup_scaler_path = VERSIONS_DIR / f"trust_scaler_PREVIOUS_before_v{version}.pkl"
        shutil.copy2(args.production_model, backup_model_path)
        shutil.copy2(args.production_scaler, backup_scaler_path)

        tmp_model = Path(str(args.production_model) + ".tmp")
        tmp_scaler = Path(str(args.production_scaler) + ".tmp")
        joblib.dump(new_model, tmp_model)
        joblib.dump(scaler, tmp_scaler)
        os.replace(tmp_model, args.production_model)
        os.replace(tmp_scaler, args.production_scaler)

        log.info("PROMOTED: v%d deployed to production (previous backed up to %s).",
                  version, backup_model_path)
        run_record["deployment"] = "promoted"
    else:
        log.info(
            "NOT PROMOTED: v%d does not clear the no-regression bar "
            "(new roc_auc=%.4f vs current=%.4f; new f1=%.4f vs current=%.4f; tolerance=%.3f). "
            "Production model left unchanged.",
            version, new_metrics["roc_auc"], current_metrics["roc_auc"],
            new_metrics["f1"], current_metrics["f1"], TOLERANCE,
        )
        run_record["deployment"] = "rejected"

    state["last_retrain_at"] = datetime.now(timezone.utc).isoformat()
    state.setdefault("history", []).append(run_record)
    save_pipeline_state(state)

    if "_doc_id" in clean_candidates.columns:
        mark_consumed(db, clean_candidates["_doc_id"].dropna().tolist())

    print(json.dumps(run_record, indent=2, default=str))
    log.info("Retraining pipeline run complete.")


if __name__ == "__main__":
    main()
