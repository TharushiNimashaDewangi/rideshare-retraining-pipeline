"""
retrain_trust_model.py  (pipeline version 2)
─────────────────────────────────────────────────────────────
Continuous retraining pipeline for the Trust Prediction Model.

Stages
  1. Export    unconsumed training_candidates from Firestore
  2. Validate  data-quality gate; duplicates removed
  3. Trigger   continue only if at least 100 VALIDATED records exist
  4. Label     proxy trust label (label_formula.py)
  5. Retrain   the trust_model_v2.0.ipynb recipe on the 12,000 base
               training rows plus the new records: SMOTE and
               RobustScaler inside each of 5 CV folds,
               RandomizedSearchCV over the same search space
  6. Evaluate  on the fixed 4,000-record golden test set
  7. Version   save the candidate (model, scaler, manifest), promoted or not
  8. Compare   with the current production model on the same golden set
  9. Deploy    promote only if the candidate passes the promotion rule

Promotion rule (see decide_promotion)
  A candidate replaces the production model only if
    (a) its ROC-AUC is at least the current model's, and
    (b) neither its ROC-AUC nor its F1 is more than TOLERANCE below
        the best value any production model has reached.
  Rule (b) compares with a fixed high-water mark, so repeated small
  losses cannot add up, which the first version of this pipeline
  allowed.

Where things are stored
  With MODEL_BUCKET set (Cloud Run Job): a Cloud Storage bucket.
  Without it (development, tests): the local folder ./store.
  The FastAPI service loads the trust model from the same bucket, so a
  promoted model goes live without rebuilding the API image.

Usage
  python retrain_trust_model.py --check   count validated candidates and exit
  python retrain_trust_model.py --run     run if the trigger is met
  python retrain_trust_model.py --run --force   run regardless of the trigger

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import imblearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

PIPELINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_DIR))
from label_formula import derive_trust_label                                  # noqa: E402
from model_store import (CURRENT_PREFIX, MODEL_FILES, STATE_KEY,              # noqa: E402
                         VERSIONS_PREFIX, get_store)
from trust_data import (BASE_FEATURES, ENGINEERED_FEATURES, SEED, TARGET,     # noqa: E402
                        EXPECTED_GOLDEN_FINGERPRINT, build_trust_features,
                        golden_fingerprint, load_base_data)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s")
log = logging.getLogger("retrain_trust_model")

MIN_NEW_RECORDS = int(os.getenv("MIN_NEW_RECORDS", "100"))
TOLERANCE = 0.005
N_CV_FOLDS = 5
N_SEARCH_ITER = int(os.getenv("N_SEARCH_ITER", "60"))     # 60 = same as the notebook
BASELINE_DIR = PIPELINE_DIR / "baseline"                   # trust-v2.0 files shipped with the pipeline
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "rideshareapp-4d675")
# Firestore collection the candidates are read from. The default is the
# collection the API writes to. An end-to-end test points one run at a
# separate collection (training_candidates_test) so that test records
# never mix with real ones; the model's manifest records which was used.
TRAINING_COLLECTION = os.getenv("TRAINING_COLLECTION", "training_candidates").strip() or "training_candidates"
SERVICE_ACCOUNT_PATH_DEFAULT = PIPELINE_DIR.parent / "rideshare_api" / "serviceAccountKey.json"

PARAM_DIST = {                                             # trust_model_v2.0.ipynb, Cell 6
    "clf__n_estimators":     [100, 200, 300, 400, 500],
    "clf__max_depth":        [3, 4, 5, 6, 7, 8],
    "clf__learning_rate":    [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20],
    "clf__subsample":        [0.60, 0.70, 0.80, 0.90, 1.00],
    "clf__colsample_bytree": [0.60, 0.70, 0.80, 0.90, 1.00],
    "clf__min_child_weight": [1, 2, 3, 5],
    "clf__gamma":            [0, 0.05, 0.10, 0.20, 0.30],
    "clf__reg_alpha":        [0, 0.01, 0.10, 0.50, 1.00],
    "clf__reg_lambda":       [0.50, 1.00, 1.50, 2.00, 3.00],
}


# ════════════════════════════════════════════════════════════════
# Firestore
# ════════════════════════════════════════════════════════════════
def connect_firestore(service_account_path: Path):
    """Local key file if present, otherwise the job's own identity (ADC)."""
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
        if not firebase_admin._apps:
            if service_account_path.exists():
                firebase_admin.initialize_app(credentials.Certificate(str(service_account_path)))
            elif os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
                firebase_admin.initialize_app(credentials.ApplicationDefault(),
                                              {"projectId": FIREBASE_PROJECT_ID})
            else:
                log.warning("No Firestore credentials (no key file, not on Cloud Run) — export disabled.")
                return None
        return firestore.client()
    except Exception as e:
        log.warning("Firestore connection failed: %s", e)
        return None


def export_new_candidates(db) -> pd.DataFrame:
    """Stage 1: every document in TRAINING_COLLECTION not yet consumed."""
    if db is None:
        return pd.DataFrame()
    rows = []
    for d in db.collection(TRAINING_COLLECTION).where("consumed", "==", False).stream():
        row = d.to_dict()
        row["_doc_id"] = d.id
        rows.append(row)
    log.info("Exported %d unconsumed training candidate(s) from Firestore collection '%s'.",
             len(rows), TRAINING_COLLECTION)
    return pd.DataFrame(rows)


def mark_consumed(db, used_ids: list[str], rejected_ids: list[str], version: str):
    """
    Used records are marked consumed with the version that used them.
    Records that failed validation are marked consumed and rejected, so
    they are not exported and counted again on every later run.
    """
    if db is None:
        return
    updates = [(i, {"consumed": True, "consumed_by": version}) for i in used_ids]
    updates += [(i, {"consumed": True, "rejected": True}) for i in rejected_ids]
    for start in range(0, len(updates), 400):               # Firestore batch limit is 500
        batch = db.batch()
        for doc_id, fields in updates[start:start + 400]:
            batch.update(db.collection(TRAINING_COLLECTION).document(doc_id), fields)
        batch.commit()
    log.info("Marked %d candidate(s) consumed and %d rejected.", len(used_ids), len(rejected_ids))


# ════════════════════════════════════════════════════════════════
# Stage 2: validation
# ════════════════════════════════════════════════════════════════
REQUIRED_COLUMNS = ["user_id", "ride_id"] + BASE_FEATURES
RANGES = {
    "avg_rating":        (1.0, 5.0),
    "cancellation_rate": (0.0, 1.0),
    "sentiment_score":   (-1.0, 1.0),
    "acceptance_rate":   (0.0, 1.0),
    "completed_trips":   (1, None),      # at least one completed trip
    "complaint_count":   (0, None),
    "account_age_days":  (1, None),
}


def filter_and_validate(df: pd.DataFrame):
    """Returns (clean_df, rejected_doc_ids, report)."""
    n0 = len(df)
    report = {"input_rows": n0, "dropped": {}, "output_rows": 0}
    if df.empty:
        return df, [], report

    all_ids = df["_doc_id"].tolist() if "_doc_id" in df.columns else []
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        log.warning("Candidate batch is missing column(s): %s", missing_cols)
        report["dropped"]["missing_columns"] = n0
        return pd.DataFrame(), all_ids, report

    df = df.copy()
    for col in BASE_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    report["dropped"]["missing_or_non_numeric"] = before - len(df)

    for col, (lo, hi) in RANGES.items():
        before = len(df)
        mask = df[col] >= lo
        if hi is not None:
            mask &= df[col] <= hi
        df = df[mask]
        report["dropped"][f"out_of_range_{col}"] = before - len(df)

    # One record per (rated user, ride). Several raters of the same ride
    # produce near-identical snapshots of the same user; keep the latest.
    before = len(df)
    if "created_at" in df.columns:
        df = df.sort_values("created_at", kind="stable", na_position="first")
    df = df.drop_duplicates(subset=["user_id", "ride_id"], keep="last")
    report["dropped"]["duplicate_user_ride"] = before - len(df)

    df = df.reset_index(drop=True)
    report["output_rows"] = len(df)
    kept = set(df["_doc_id"]) if "_doc_id" in df.columns else set()
    rejected = [i for i in all_ids if i not in kept]
    return df, rejected, report


# ════════════════════════════════════════════════════════════════
# Models, metrics, store helpers
# ════════════════════════════════════════════════════════════════
def evaluate(model, scaler, X: pd.DataFrame, y_true: np.ndarray) -> dict:
    Xs = scaler.transform(X)
    prob = model.predict_proba(Xs)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy":  round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def _dump(obj) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()


def _load(data: bytes):
    return joblib.load(io.BytesIO(data))


def bootstrap_store(store) -> None:
    """First run: install the shipped trust-v2.0 files as the production model."""
    if all(store.exists(f"{CURRENT_PREFIX}/{f}") for f in MODEL_FILES):
        return
    log.info("Store has no production trust model — installing the baseline from %s.", BASELINE_DIR)
    for f in MODEL_FILES:
        data = (BASELINE_DIR / f).read_bytes()
        store.write_bytes(f"{CURRENT_PREFIX}/{f}", data)
        manifest = json.loads((BASELINE_DIR / "trust_model_manifest.json").read_text())
        store.write_bytes(f"{VERSIONS_PREFIX}/{manifest['model_version']}/{f}", data)


def load_current(store):
    model = _load(store.read_bytes(f"{CURRENT_PREFIX}/trust_model_xgb.pkl"))
    scaler = _load(store.read_bytes(f"{CURRENT_PREFIX}/trust_scaler.pkl"))
    manifest = json.loads(store.read_bytes(f"{CURRENT_PREFIX}/trust_model_manifest.json"))
    return model, scaler, manifest


def load_state(store) -> dict:
    if store.exists(STATE_KEY):
        return json.loads(store.read_bytes(STATE_KEY))
    return {"pipeline_version": 2, "retrain_count": 0, "production_version": None,
            "best_metrics": None, "last_run_at": None, "history": []}


def save_state(store, state: dict) -> None:
    store.write_bytes(STATE_KEY, json.dumps(state, indent=2, default=str).encode())


def decide_promotion(new: dict, current: dict, best: dict, tolerance: float = TOLERANCE):
    """Returns (promote: bool, reasons: list[str])."""
    reasons = []
    if new["roc_auc"] < current["roc_auc"]:
        reasons.append(f"ROC-AUC {new['roc_auc']:.4f} is below the current model's {current['roc_auc']:.4f}")
    for metric in ("roc_auc", "f1"):
        floor = round(best[metric] - tolerance, 4)
        if new[metric] < floor:
            reasons.append(f"{metric} {new[metric]:.4f} is more than {tolerance} below the best ever "
                           f"({best[metric]:.4f})")
    return (len(reasons) == 0), reasons


def train_candidate(train_df: pd.DataFrame, n_iter: int = N_SEARCH_ITER):
    """Stage 5. Returns (model, scaler, best_cv_auc, best_params)."""
    X = build_trust_features(train_df)
    y = train_df[TARGET].astype(int)

    pipe = ImbPipeline([
        ("smote", SMOTE(random_state=SEED)),
        ("scaler", RobustScaler()),
        ("clf", XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED, verbosity=0)),
    ])
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(pipe, PARAM_DIST, n_iter=n_iter, cv=cv, scoring="roc_auc",
                                random_state=SEED, n_jobs=-1, verbose=0)
    log.info("RandomizedSearchCV: %d candidates x %d folds on %d rows (SMOTE inside each fold)...",
             n_iter, N_CV_FOLDS, len(X))
    search.fit(X, y)
    best = search.best_estimator_
    params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
    return best.named_steps["clf"], best.named_steps["scaler"], float(search.best_score_), params


# ════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════
def run(args, store=None, db="auto") -> dict:
    """Runs the pipeline and returns a summary dict (also printed as JSON)."""
    now = datetime.now(timezone.utc)
    store = store or get_store()
    log.info("=" * 70)
    log.info("Retraining pipeline v2 started at %s | store: %s", now.isoformat(), store.description)

    if db == "auto":
        db = connect_firestore(Path(args.service_account))

    # ── Stage 1 + 2: export, validate ───────────────────────────
    raw = export_new_candidates(db)
    clean, rejected_ids, filter_report = filter_and_validate(raw)
    n_valid = len(clean)
    log.info("Validation: %s", filter_report)

    if args.check or not args.run:
        summary = {"action": "check", "exported": len(raw), "validated": n_valid,
                   "trigger_threshold": MIN_NEW_RECORDS, "would_run": n_valid >= MIN_NEW_RECORDS}
        print(json.dumps(summary, indent=2))
        return summary

    # ── Stage 3: trigger on VALIDATED records ───────────────────
    if n_valid < MIN_NEW_RECORDS and not args.force:
        summary = {"action": "skipped", "exported": len(raw), "validated": n_valid,
                   "trigger_threshold": MIN_NEW_RECORDS,
                   "reason": f"only {n_valid} validated record(s); {MIN_NEW_RECORDS} needed"}
        log.info("Skipping retrain: %s.", summary["reason"])
        print(json.dumps(summary, indent=2))
        return summary
    if n_valid == 0:
        summary = {"action": "skipped", "exported": len(raw), "validated": 0,
                   "reason": "no valid candidates"}
        print(json.dumps(summary, indent=2))
        return summary

    # ── Base data and golden test set ───────────────────────────
    base_train_df, golden_df = load_base_data()
    fp = golden_fingerprint(golden_df)
    if fp != EXPECTED_GOLDEN_FINGERPRINT:
        raise RuntimeError("Golden test set fingerprint mismatch: the regenerated base dataset "
                           "differs from the one trust-v2.0 was evaluated on. Aborting.")
    X_golden, y_golden = build_trust_features(golden_df), golden_df[TARGET].to_numpy(dtype=int)

    # ── Current production model ────────────────────────────────
    bootstrap_store(store)
    cur_model, cur_scaler, cur_manifest = load_current(store)
    current_version = cur_manifest.get("model_version", "unknown")
    current_metrics = evaluate(cur_model, cur_scaler, X_golden, y_golden)
    log.info("Current production model %s on the golden set: %s", current_version, current_metrics)

    state = load_state(store)
    if state["best_metrics"] is None:
        state["best_metrics"] = {"roc_auc": current_metrics["roc_auc"], "f1": current_metrics["f1"],
                                 "version": current_version}
        state["production_version"] = current_version
    best = state["best_metrics"]

    # ── Stage 4: proxy labels ───────────────────────────────────
    labels, scores = derive_trust_label(*[clean[c] for c in BASE_FEATURES])
    clean = clean.copy()
    clean[TARGET] = labels
    log.info("Proxy labels for %d new record(s): %.1f%% trustworthy.", n_valid, 100 * float(np.mean(labels)))

    # ── Stage 5: retrain ────────────────────────────────────────
    combined = pd.concat([base_train_df[BASE_FEATURES + [TARGET]],
                          clean[BASE_FEATURES + [TARGET]]], ignore_index=True)
    new_model, new_scaler, best_cv_auc, best_params = train_candidate(combined, args.n_iter)

    # ── Stage 6: evaluate ───────────────────────────────────────
    new_metrics = evaluate(new_model, new_scaler, X_golden, y_golden)
    log.info("Candidate on the golden set: %s", new_metrics)

    # ── Stage 8 + 9 decision ────────────────────────────────────
    promote, reasons = decide_promotion(new_metrics, current_metrics, best)

    # ── Stage 7: version (always saved) ─────────────────────────
    state["retrain_count"] += 1
    base_version = cur_manifest.get("base_version") or current_version.split("-r")[0]
    version = f"{base_version}-r{state['retrain_count']}"
    model_bytes, scaler_bytes = _dump(new_model), _dump(new_scaler)
    manifest = {
        "model_name": "trust_prediction",
        "model_version": version,
        "base_version": base_version,
        "parent_version": current_version,
        "produced_by": "retraining_pipeline/retrain_trust_model.py (pipeline v2)",
        "trained_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "algorithm": "XGBoost (tuned with RandomizedSearchCV, SMOTE inside each CV fold)",
        "n_rows": int(len(combined)),
        "n_base_training_rows": int(len(base_train_df)),
        "n_new_records": int(n_valid),
        "candidate_collection": TRAINING_COLLECTION,
        "seed": SEED,
        "features": ENGINEERED_FEATURES,
        "output": "trust_score = P(trustworthy); tiers high >= 0.70, medium >= 0.40, low < 0.40",
        "tier_thresholds": {"high": 0.70, "medium": 0.40},
        "training_ranges": cur_manifest.get("training_ranges"),
        "best_params": best_params,
        "best_cv_auc": round(best_cv_auc, 4),
        "test_metrics_threshold_0_5": {"Accuracy": new_metrics["accuracy"], "Precision": new_metrics["precision"],
                                       "Recall": new_metrics["recall"], "F1": new_metrics["f1"],
                                       "ROC-AUC": new_metrics["roc_auc"]},
        "golden_test_set": {"n": int(len(golden_df)), "fingerprint_sha256": fp},
        "model_file_md5": hashlib.md5(model_bytes).hexdigest(),
        "library_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                             "imbalanced-learn": imblearn.__version__},
    }
    files = {"trust_model_xgb.pkl": model_bytes, "trust_scaler.pkl": scaler_bytes,
             "trust_model_manifest.json": json.dumps(manifest, indent=2).encode()}
    for name, data in files.items():
        store.write_bytes(f"{VERSIONS_PREFIX}/{version}/{name}", data)

    # ── Stage 9: deploy if it passes ────────────────────────────
    if promote:
        # The manifest is written last: the API watches it to detect a new model.
        for name in ("trust_model_xgb.pkl", "trust_scaler.pkl", "trust_model_manifest.json"):
            store.write_bytes(f"{CURRENT_PREFIX}/{name}", files[name])
        state["production_version"] = version
        if new_metrics["roc_auc"] > best["roc_auc"] or (new_metrics["roc_auc"] == best["roc_auc"]
                                                        and new_metrics["f1"] > best["f1"]):
            state["best_metrics"] = {"roc_auc": new_metrics["roc_auc"], "f1": new_metrics["f1"],
                                     "version": version}
        log.info("PROMOTED: %s is now the production trust model (was %s).", version, current_version)
    else:
        log.info("NOT PROMOTED: %s kept in versions/ only. %s", version, "; ".join(reasons))

    record = {
        "version": version, "run_at_utc": manifest["trained_at_utc"],
        "candidate_collection": TRAINING_COLLECTION,
        "exported": int(len(raw)), "validated": int(n_valid), "filter_report": filter_report,
        "new_positive_rate": round(float(np.mean(labels)), 4),
        "n_total_training_rows": int(len(combined)),
        "best_cv_auc": round(best_cv_auc, 4), "best_params": best_params,
        "candidate_metrics": new_metrics,
        "current_version": current_version, "current_metrics": current_metrics,
        "best_metrics_before": best,
        "promoted": bool(promote), "rejection_reasons": reasons,
        "production_version_after": state["production_version"],
    }
    state["last_run_at"] = now.isoformat()
    state["history"].append(record)
    save_state(store, state)

    if "_doc_id" in clean.columns:
        mark_consumed(db, clean["_doc_id"].dropna().tolist(), rejected_ids, version)

    summary = {"action": "retrained", **record}
    print(json.dumps(summary, indent=2, default=str))
    log.info("Retraining pipeline run complete.")
    return summary


def build_arg_parser():
    ap = argparse.ArgumentParser(description="Trust model retraining pipeline (v2)")
    ap.add_argument("--check", action="store_true", help="count validated candidates and exit")
    ap.add_argument("--run", action="store_true", help="run the pipeline if the trigger is met")
    ap.add_argument("--force", action="store_true", help="ignore the 100-record trigger")
    ap.add_argument("--n-iter", type=int, default=N_SEARCH_ITER, help="RandomizedSearchCV candidates")
    ap.add_argument("--service-account", default=str(SERVICE_ACCOUNT_PATH_DEFAULT))
    return ap


if __name__ == "__main__":
    run(build_arg_parser().parse_args())
