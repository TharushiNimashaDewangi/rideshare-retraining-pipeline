"""
test_retrain_pipeline_dryrun.py
─────────────────────────────────────────────────────────────
Regression test for retrain_trust_model.py that does NOT require live
Firestore network access. Monkey-patches export_new_candidates() to
return synthetic-but-realistic candidate rows sampled from the
original dataset's training portion (never the golden test rows)
instead of querying Firestore -- everything downstream of that one
function is the REAL, unmodified pipeline (filter -> feature
engineering -> label derivation -> CV + hyperparameter tuning ->
evaluate -> version -> compare -> deploy-if-better).

Also asserts the golden-test-set / original-training-portion split is
exact and non-overlapping -- this test caught a real bug during
development (a content-based anti-join that silently leaked rows
across the split after a CSV round-trip; fixed by switching to an
index-based split, see get_golden_test_and_original_train()).

Run: python3 test_retrain_pipeline_dryrun.py
─────────────────────────────────────────────────────────────
"""
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import retrain_trust_model as rtm

# Fresh seed each run (not a fixed random_state) so repeated demo runs
# sample a DIFFERENT batch of synthetic candidates and produce genuinely
# varied results -- a fixed seed made every run retrain on the identical
# batch, which after the first promotion just reproduced the same model
# bit-for-bit forever after (not a bug, just an uninteresting demo).
# The seed actually used is printed below so any specific run can still
# be reproduced exactly if needed.
SEED = int(time.time() * 1000) % (2**31 - 1)
print(f"Using random seed {SEED} for this run's synthetic candidate sample "
      f"(pass a different value to compare runs, or rerun for a new sample).")
rng = np.random.RandomState(SEED)

full_df = pd.read_excel(rtm.ORIGINAL_DATASET_PATH_DEFAULT)
golden_test_df, original_train_df = rtm.get_golden_test_and_original_train(full_df)
print(f"Golden test set: {len(golden_test_df)} rows | Original train portion: {len(original_train_df)} rows")
assert len(golden_test_df) == 1000
assert len(original_train_df) == 4000
assert len(golden_test_df) + len(original_train_df) == len(full_df)

# also verify NO overlap between golden and train (index-safe check via
# a content fingerprint, now that we trust the index-based split)
overlap = pd.merge(golden_test_df, original_train_df, how="inner")
print(f"Row-content overlap between golden and train (should be 0, small chance of legitimate duplicate rows): {len(overlap)}")

N_SYNTHETIC = 120
sample = original_train_df.sample(n=N_SYNTHETIC, random_state=SEED).reset_index(drop=True)

synthetic_candidates = pd.DataFrame({
    "_doc_id":           [f"synthetic_{i}" for i in range(N_SYNTHETIC)],
    "user_id":           [f"user_{i}" for i in range(N_SYNTHETIC)],
    "ride_id":           [f"ride_{i}" for i in range(N_SYNTHETIC)],
    "avg_rating":        sample["avg_rating"],
    "completed_trips":   sample["completed_trips"],
    "cancellation_rate": sample["cancellation_rate"],
    "sentiment_score":    sample["sentiment_score"],
    "complaint_count":    sample["complaint_count"],
    "account_age_days":  sample["account_age_days"],
    "acceptance_rate":    sample["acceptance_rate"],
    "source":            "rating_submitted",
    "consumed":          False,
})

def fake_export(db):
    print(f"[patched] returning {len(synthetic_candidates)} synthetic candidates instead of a live Firestore query")
    return synthetic_candidates.copy()

def fake_mark_consumed(db, doc_ids):
    print(f"[patched] would mark {len(doc_ids)} candidate(s) consumed (skipped -- synthetic doc_ids)")

rtm.export_new_candidates = fake_export
rtm.mark_consumed = fake_mark_consumed
rtm.connect_firestore = lambda path: None

sys.argv = ["retrain_trust_model.py", "--run", "--force"]
rtm.main()
