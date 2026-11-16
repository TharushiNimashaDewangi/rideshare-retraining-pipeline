"""
seed_test_candidates.py
─────────────────────────────────────────────────────────────
Creates (and later removes) synthetic training candidates for an
end-to-end test of the retraining pipeline on Cloud Run.

The records go into a SEPARATE Firestore collection,
`training_candidates_test`. The script refuses to write to or delete
from any collection whose name does not end in "_test", so it cannot
touch the real `training_candidates` collection the API writes to.

The users come from the same generator as the thesis dataset, with a
different random seed, so they are new users with the same
distributions. Every document is marked source = "pipeline_cloud_test".
Document IDs are fixed (test_doc_0000, ...), so running --seed twice
does not create duplicates.

Usage (from the retraining_pipeline folder, with the API's venv):
  ../rideshare_api/venv/bin/python seed_test_candidates.py --status
  ../rideshare_api/venv/bin/python seed_test_candidates.py --seed 120
  ../rideshare_api/venv/bin/python seed_test_candidates.py --delete

Run the pipeline against the test collection with the environment
variable TRAINING_COLLECTION=training_candidates_test.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PIPELINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_DIR))
from trust_data import BASE_FEATURES, COUNT_FEATURES, generate_trust_dataset      # noqa: E402

TEST_COLLECTION = "training_candidates_test"
TEST_SOURCE = "pipeline_cloud_test"
TEST_SEED = 2026                       # the thesis dataset uses seed 42
MAX_RECORDS = 500
SERVICE_ACCOUNT_PATH_DEFAULT = PIPELINE_DIR.parent / "rideshare_api" / "serviceAccountKey.json"


def require_test_collection(name: str) -> str:
    """Safety guard: only collections ending in '_test' may be written or deleted."""
    if not name.endswith("_test"):
        raise SystemExit(f"Refusing to touch collection '{name}': the name must end in '_test'.")
    return name


def build_test_candidates(n: int, seed: int = TEST_SEED) -> pd.DataFrame:
    """n synthetic users with at least one completed trip, as Firestore-ready rows."""
    if not 1 <= n <= MAX_RECORDS:
        raise SystemExit(f"--seed must be between 1 and {MAX_RECORDS}.")
    users = generate_trust_dataset(n=max(4 * n, 400), seed=seed)
    users = users[users["completed_trips"] >= 1].head(n).reset_index(drop=True)
    if len(users) < n:
        raise SystemExit(f"Could only build {len(users)} valid records.")
    rows = users[BASE_FEATURES].copy()
    rows.insert(0, "ride_id", [f"test_ride_{i:04d}" for i in range(n)])
    rows.insert(0, "user_id", [f"test_user_{i:04d}" for i in range(n)])
    return rows


def to_document(row: pd.Series) -> dict:
    doc = {"user_id": row["user_id"], "ride_id": row["ride_id"]}
    for feature in BASE_FEATURES:
        value = row[feature]
        doc[feature] = int(value) if feature in COUNT_FEATURES else round(float(value), 6)
    doc.update({"source": TEST_SOURCE, "consumed": False, "is_test": True})
    return doc


def connect(service_account_path: Path):
    import firebase_admin
    from firebase_admin import credentials, firestore
    if not service_account_path.exists():
        raise SystemExit(f"Service account key not found at {service_account_path}.")
    if not firebase_admin._apps:
        firebase_admin.initialize_app(credentials.Certificate(str(service_account_path)))
    return firestore.client()


def status(db, collection: str) -> dict:
    docs = [d.to_dict() for d in db.collection(collection).stream()]
    summary = {"collection": collection, "documents": len(docs),
               "unconsumed": sum(1 for d in docs if d.get("consumed") is False),
               "consumed": sum(1 for d in docs if d.get("consumed") is True),
               "consumed_by": sorted({d["consumed_by"] for d in docs if d.get("consumed_by")})}
    print(summary)
    return summary


def seed(db, collection: str, n: int) -> int:
    from firebase_admin import firestore
    rows = build_test_candidates(n)
    for start in range(0, n, 400):                          # Firestore batch limit is 500
        batch = db.batch()
        for i in range(start, min(start + 400, n)):
            doc = to_document(rows.iloc[i])
            doc["created_at"] = firestore.SERVER_TIMESTAMP
            batch.set(db.collection(collection).document(f"test_doc_{i:04d}"), doc)
        batch.commit()
    print(f"Wrote {n} test candidate(s) to '{collection}'.")
    return n


def delete_all(db, collection: str) -> int:
    deleted = 0
    while True:
        docs = list(db.collection(collection).limit(400).stream())
        if not docs:
            break
        batch = db.batch()
        for d in docs:
            batch.delete(d.reference)
        batch.commit()
        deleted += len(docs)
    print(f"Deleted {deleted} document(s) from '{collection}'.")
    return deleted


def main(argv=None):
    ap = argparse.ArgumentParser(description="Synthetic candidates for the pipeline's cloud test")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="count the documents in the test collection")
    group.add_argument("--seed", type=int, metavar="N", help="write N test candidates (replaces same-numbered ones)")
    group.add_argument("--delete", action="store_true", help="delete every document in the test collection")
    ap.add_argument("--collection", default=TEST_COLLECTION, help="must end in '_test'")
    ap.add_argument("--service-account", default=str(SERVICE_ACCOUNT_PATH_DEFAULT))
    args = ap.parse_args(argv)

    collection = require_test_collection(args.collection)
    db = connect(Path(args.service_account))
    if args.seed is not None:
        seed(db, collection, args.seed)
    elif args.delete:
        delete_all(db, collection)
    status(db, collection)


if __name__ == "__main__":
    main()
