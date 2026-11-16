"""
test_retrain_pipeline.py
─────────────────────────────────────────────────────────────
Tests for retraining pipeline v2. Needs no network and no Firestore:
candidates are synthetic, the store is a temporary local folder, and
the production model in rideshare_api/models is never touched.

Run:  python test_retrain_pipeline.py          (about 2 minutes)
      python test_retrain_pipeline.py --full   also rebuilds trust-v2.0
                                               from scratch (about 3 more minutes)
─────────────────────────────────────────────────────────────
"""
import json
import logging
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

import retrain_trust_model as rtm
import trust_data as td
from label_formula import derive_trust_label
from model_store import CURRENT_PREFIX, STATE_KEY, VERSIONS_PREFIX, LocalStore

PASSED = []


def check(condition, message):
    print(("PASS  " if condition else "FAIL  ") + message)
    PASSED.append(bool(condition))


def make_candidates(n, seed, prefix="c"):
    """Realistic candidates: fresh synthetic users from the dataset generator, users with >= 1 trip."""
    users = td.generate_trust_dataset(n=max(4 * n, 400), seed=seed)
    users = users[users["completed_trips"] >= 1].head(n).reset_index(drop=True)
    df = users[td.BASE_FEATURES].copy()
    df.insert(0, "ride_id", [f"{prefix}_ride_{i}" for i in range(len(df))])
    df.insert(0, "user_id", [f"{prefix}_user_{i}" for i in range(len(df))])
    df.insert(0, "_doc_id", [f"{prefix}_doc_{i}" for i in range(len(df))])
    df["consumed"] = False
    return df


class FakeDB:
    """Stands in for Firestore: export returns the frame, consumed marks are recorded."""
    def __init__(self, frame):
        self.frame, self.used, self.rejected = frame, [], []


def run_pipeline(store, frame, force=False, n_iter=4):
    db = FakeDB(frame)
    rtm.export_new_candidates = lambda _db: _db.frame.copy()
    rtm.mark_consumed = lambda _db, used, rejected, version: (_db.used.extend(used), _db.rejected.extend(rejected))
    argv = ["--run", "--n-iter", str(n_iter)] + (["--force"] if force else [])
    summary = rtm.run(rtm.build_arg_parser().parse_args(argv), store=store, db=db)
    return summary, db


# ── 1. Base data and golden test set ────────────────────────────
train_df, golden_df = td.load_base_data()
check(len(train_df) == 12000 and len(golden_df) == 4000, "base split is 12,000 training / 4,000 golden rows")
check(len(set(train_df.index) & set(golden_df.index)) == 0, "no golden row is in the training data")
check(td.golden_fingerprint(golden_df) == td.EXPECTED_GOLDEN_FINGERPRINT, "golden test set fingerprint matches")

store = LocalStore(tempfile.mkdtemp(prefix="retrain_test_"))
rtm.bootstrap_store(store)
model, scaler, manifest = rtm.load_current(store)
base_metrics = rtm.evaluate(model, scaler, td.build_trust_features(golden_df), golden_df[td.TARGET].to_numpy())
check(manifest["model_version"] == "trust-v2.0" and base_metrics["accuracy"] == 0.9163 and base_metrics["roc_auc"] == 0.9734,
      f"baseline trust-v2.0 reproduces its Colab test metrics on the golden set ({base_metrics['accuracy']}, {base_metrics['roc_auc']})")

# ── 2. Label formula ────────────────────────────────────────────
full = td.generate_trust_dataset()
labels, _ = derive_trust_label(*[full[c] for c in td.BASE_FEATURES])
agreement = float((labels == full[td.TARGET]).mean())
check(agreement > 0.90, f"proxy label agrees with the dataset label on {agreement:.1%} of records (the rest differ only by the dataset's noise)")
r = (full["avg_rating"] - 1) / 4; t = np.log1p(full["completed_trips"]) / np.log1p(500)
a = np.log1p(full["account_age_days"]) / np.log1p(1095); c = np.clip(1 - full["complaint_count"] / 10, 0, 1)
noise_free = (0.30*r + 0.20*t + 0.20*(1-full["cancellation_rate"]) + 0.15*((full["sentiment_score"]+1)/2) + 0.10*c + 0.05*a) >= 0.5
check(bool((labels == noise_free.astype(int)).all()), "proxy label equals the dataset generator's formula without noise on all 20,000 records")

# ── 3. Validation ───────────────────────────────────────────────
good = make_candidates(50, seed=7)
bad = good.head(6).copy()
bad["_doc_id"] = [f"bad_{i}" for i in range(6)]; bad["ride_id"] = [f"bad_ride_{i}" for i in range(6)]
bad.loc[bad.index[0], "avg_rating"] = 9.0
bad.loc[bad.index[1], "cancellation_rate"] = -0.2
bad.loc[bad.index[2], "completed_trips"] = 0
bad.loc[bad.index[3], "sentiment_score"] = np.nan
bad["account_age_days"] = bad["account_age_days"].astype(object); bad.loc[bad.index[4], "account_age_days"] = "abc"
bad.loc[bad.index[5], "complaint_count"] = -1
dupes = good.head(10).copy(); dupes["_doc_id"] = [f"dupe_{i}" for i in range(10)]     # same user + ride, other rater
batch = pd.concat([good, bad, dupes], ignore_index=True)
clean, rejected, report = rtm.filter_and_validate(batch)
check(len(clean) == 50 and len(rejected) == 16, f"validation keeps 50 of 66 rows, rejects 16 (6 invalid + 10 duplicates): {report['dropped']}")
check(report["dropped"]["duplicate_user_ride"] == 10, "duplicates are detected on (user_id, ride_id)")

# ── 4. Trigger counts VALIDATED records ─────────────────────────
many_dupes = pd.concat([make_candidates(60, seed=11)] * 3, ignore_index=True)
many_dupes["_doc_id"] = [f"d_{i}" for i in range(len(many_dupes))]
summary, db = run_pipeline(store, many_dupes)
check(summary["action"] == "skipped" and summary["exported"] == 180 and summary["validated"] == 60,
      "180 raw documents but only 60 valid -> retraining is skipped (trigger needs 100 validated)")
check(not store.exists(STATE_KEY) and db.used == [], "a skipped run changes nothing")

# ── 5. Promotion rule ───────────────────────────────────────────
best = {"roc_auc": 0.9734, "f1": 0.9468}
cur = {"roc_auc": 0.9734, "f1": 0.9468}
check(rtm.decide_promotion({"roc_auc": 0.9740, "f1": 0.9470}, cur, best)[0], "better candidate is promoted")
check(rtm.decide_promotion({"roc_auc": 0.9734, "f1": 0.9440}, cur, best)[0], "equal ROC-AUC, F1 within tolerance of the best -> promoted")
check(not rtm.decide_promotion({"roc_auc": 0.9733, "f1": 0.9500}, cur, best)[0], "ROC-AUC below the current model -> rejected")
check(not rtm.decide_promotion({"roc_auc": 0.9740, "f1": 0.9400}, cur, best)[0], "F1 more than 0.005 below the best ever -> rejected")
drifted_current = {"roc_auc": 0.9700, "f1": 0.9430}
check(not rtm.decide_promotion({"roc_auc": 0.9701, "f1": 0.9400}, drifted_current, best)[0],
      "no downward ratchet: a candidate within 0.005 of a weaker current model is still rejected when it is below the best-ever floor")

# ── 6. End-to-end run with 120 new records ──────────────────────
summary, db = run_pipeline(store, make_candidates(120, seed=21, prefix="run1"))
v1 = summary["version"]
check(summary["action"] == "retrained" and v1 == "trust-v2.0-r1" and summary["n_total_training_rows"] == 12120,
      f"end-to-end run trains {v1} on 12,000 base + 120 new rows")
check(all(store.exists(f"{VERSIONS_PREFIX}/{v1}/{f}") for f in rtm.MODEL_FILES), "candidate model, scaler and manifest are saved under versions/")
state = json.loads(store.read_bytes(STATE_KEY))
live = json.loads(store.read_bytes(f"{CURRENT_PREFIX}/trust_model_manifest.json"))["model_version"]
check(live == state["production_version"] == (v1 if summary["promoted"] else "trust-v2.0"),
      f"promoted={summary['promoted']}; production model is {live}, consistent with the state file"
      + ("" if summary["promoted"] else f" (reason: {summary['rejection_reasons'][0]})"))
check(len(db.used) == 120 and state["retrain_count"] == 1, "all 120 used records are marked consumed; history has 1 run")
m, s, _ = rtm.load_current(store)
after = rtm.evaluate(m, s, td.build_trust_features(golden_df), golden_df[td.TARGET].to_numpy())
check(after["roc_auc"] >= base_metrics["roc_auc"] - 1e-9, f"production ROC-AUC never decreases ({base_metrics['roc_auc']} -> {after['roc_auc']})")
print(f"      candidate: acc {summary['candidate_metrics']['accuracy']}, f1 {summary['candidate_metrics']['f1']}, auc {summary['candidate_metrics']['roc_auc']}"
      f" | current: f1 {summary['current_metrics']['f1']}, auc {summary['current_metrics']['roc_auc']}")

# ── 7. Second run: version numbers continue ─────────────────────
summary2, _ = run_pipeline(store, make_candidates(110, seed=33, prefix="run2"))
state = json.loads(store.read_bytes(STATE_KEY))
check(summary2["version"] == "trust-v2.0-r2" and len(state["history"]) == 2, "second run produces trust-v2.0-r2; history has 2 runs")
check(state["best_metrics"]["roc_auc"] >= 0.9734, f"best-ever ROC-AUC on record is {state['best_metrics']['roc_auc']} ({state['best_metrics']['version']})")

# ── 8. Optional: rebuild trust-v2.0 from scratch ────────────────
if "--full" in sys.argv:
    model, scaler, cv_auc, params = rtm.train_candidate(train_df[td.BASE_FEATURES + [td.TARGET]].reset_index(drop=True), 60)
    base_model, base_scaler, base_manifest = rtm._load((rtm.BASELINE_DIR / "trust_model_xgb.pkl").read_bytes()), \
        rtm._load((rtm.BASELINE_DIR / "trust_scaler.pkl").read_bytes()), json.loads((rtm.BASELINE_DIR / "trust_model_manifest.json").read_text())
    X = td.build_trust_features(golden_df)
    diff = float(np.abs(model.predict_proba(scaler.transform(X))[:, 1] - base_model.predict_proba(base_scaler.transform(X))[:, 1]).max())
    check(params == base_manifest["best_params"] and diff < 1e-6,
          f"with no new data the pipeline rebuilds trust-v2.0 exactly (same parameters, max probability difference {diff:.1e})")

# ── Candidate collection setting and the cloud-test seeding script ──
import seed_test_candidates as seeder                                   # noqa: E402

check(rtm.TRAINING_COLLECTION == "training_candidates",
      "by default candidates are read from the real 'training_candidates' collection")


class _FakeDoc:
    def __init__(self, doc_id, data):
        self.id, self._data = doc_id, data

    def to_dict(self):
        return dict(self._data)


class _FakeCollection:
    def __init__(self, db, name):
        self.db, self.name = db, name

    def where(self, field, op, value):
        return self

    def stream(self):
        return [_FakeDoc(i, d) for i, d in self.db.data.get(self.name, {}).items() if d.get("consumed") is False]

    def document(self, doc_id):
        return (self.name, doc_id)


class _FakeBatch:
    def __init__(self, db):
        self.db = db

    def update(self, ref, fields):
        self.db.data[ref[0]][ref[1]].update(fields)

    def commit(self):
        pass


class _FakeFirestore:
    def __init__(self, data):
        self.data = data

    def collection(self, name):
        return _FakeCollection(self, name)

    def batch(self):
        return _FakeBatch(self)


import importlib                                                        # noqa: E402
fresh = importlib.reload(importlib.import_module("retrain_trust_model"))
fake = _FakeFirestore({"training_candidates": {"real_1": {"consumed": False}},
                       "training_candidates_test": {"t_1": {"consumed": False}, "t_2": {"consumed": False}}})
saved_collection = fresh.TRAINING_COLLECTION
fresh.TRAINING_COLLECTION = "training_candidates_test"
exported = fresh.export_new_candidates(fake)
fresh.mark_consumed(fake, ["t_1"], ["t_2"], "trust-v2.0-r1")
fresh.TRAINING_COLLECTION = saved_collection
check(sorted(exported["_doc_id"]) == ["t_1", "t_2"], "with TRAINING_COLLECTION set, export reads only the test collection")
check(fake.data["training_candidates"]["real_1"] == {"consumed": False}
      and fake.data["training_candidates_test"]["t_1"].get("consumed_by") == "trust-v2.0-r1"
      and fake.data["training_candidates_test"]["t_2"].get("rejected") is True,
      "consumed marks go to the test collection; the real collection is untouched")

test_rows = seeder.build_test_candidates(120)
test_clean, test_rejected, _ = rtm.filter_and_validate(test_rows.assign(_doc_id=[f"d{i}" for i in range(120)]))
check(len(test_clean) == 120 and not test_rejected, "the 120 seeded test candidates all pass validation")
overlap = pd.merge(test_rows[td.BASE_FEATURES].round(6), golden_df[td.BASE_FEATURES].round(6), how="inner")
check(len(overlap) == 0, "no seeded test candidate is a copy of a golden test record")
doc = seeder.to_document(test_rows.iloc[0])
check(doc["source"] == "pipeline_cloud_test" and doc["is_test"] is True and doc["consumed"] is False
      and isinstance(doc["completed_trips"], int), "seeded documents are labelled as test data, with integer counts")
try:
    seeder.require_test_collection("training_candidates")
    guarded = False
except SystemExit:
    guarded = True
check(guarded and seeder.require_test_collection("training_candidates_test") == "training_candidates_test",
      "the seeding script refuses to touch the real collection")

print(f"\n{sum(PASSED)}/{len(PASSED)} checks passed")
sys.exit(0 if all(PASSED) else 1)
