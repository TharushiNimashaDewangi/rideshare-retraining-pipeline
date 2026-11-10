# Continuous Retraining Pipeline — Trust Prediction Model

Implements the project's Continuous Learning Pipeline requirement: store
completed-ride outcomes in Firebase, collect new validated records,
automatically retrain once >= 100 new validated records accumulate,
validate data quality, version trained models, compare a newly trained
model against the current production model, and deploy only if it
improves.

## The label problem (read this first)

No real, independently-observed ground-truth trust label exists anywhere
in this system. Firestore stores only 7 raw behavioural fields
(`avg_rating`, `completed_trips`, `cancellation_rate`, `sentiment_score`,
`complaint_count`, `account_age_days`, `acceptance_rate`) plus the live
model's own `trust_score` prediction — nothing reflecting a verified
incident or report. This is true of the *original* 5,000-row training
dataset too: its `trust_label` column is exactly `1 if trust_score >= 0.5
else 0` (verified: 100% agreement), and `trust_score` itself was built
from a hand-crafted weighted composite of those same 7 features (fitting
a linear regression of `trust_score` against normalised features on the
real dataset gets R² = 0.952 — the recovered weights land close to what
`Colab implementation/model explanation special.pdf` already documents:
30% avg_rating stated vs. 33.2% recovered, 20% cancellation_rate stated
vs. 23.0% recovered).

So this was never a system with real ground-truth trust labels — it's a
research-scale, non-commercial simulation, and that's a reasonable thing
for an MSc project to be. The pipeline's job is to stay honest about that
rather than pretend otherwise. `label_formula.py` reapplies the SAME
reconstructed weighted formula to new production records, independent of
the live model's own prediction (labelling with the model's own output
would be circular — it would just learn to agree with itself more).

**Disclosed limitation, worth citing directly in the thesis limitations
section:** this is a proxy label, not a verified ground truth. The
real-world replacement would be a "report this user" feature — if a
rider or driver reports someone for a safety/behaviour issue, that's a
genuinely independent signal (`label=0`), with everyone who accumulates
trips without ever being reported serving as `label=1`. Not built here;
flagged as future work.

## The 9 stages

| # | Stage | Where |
|---|---|---|
| 1 | Export | `export_new_candidates()` — unconsumed `training_candidates` docs from Firestore |
| 2 | Filter / validate | `filter_and_validate()` — ranges, missing fields, duplicate `ride_id`, insufficient history |
| 3 | Feature engineering | `build_trust_features()` — copied verbatim from `main.py`, same 13 features, same order |
| 4 | Label derivation | `label_formula.derive_trust_label()` — the reconstructed weighted formula |
| 5 | Retrain | `RandomizedSearchCV` (15 iters, 5-fold `StratifiedKFold`, `scoring="roc_auc"`) over `XGBClassifier`, combining the original dataset's training portion with validated new candidates |
| 6 | Evaluate | accuracy / precision / recall / F1 / ROC-AUC / confusion matrix on the **golden test set** |
| 7 | Version | `models_versions/trust_model_xgb_v{N}_{timestamp}.pkl` + scaler, full run metadata appended to `pipeline_state.json` |
| 8 | Compare | current production model evaluated on the *same* golden test set |
| 9 | Deploy-if-better | promote only if new ROC-AUC and F1 are each within `TOLERANCE` (0.005) of, or better than, current — else leave production untouched |

## The golden test set

Carved out **once**, on the pipeline's first run, from the original
5,000-row dataset (`test_size=0.2`, `random_state=42`, stratified) and
persisted to `golden_test_set.csv` + `golden_test_indices.json`. It never
changes across future retrains, however much new data accumulates — this
is what makes "new model vs. current model" comparisons meaningful over
time rather than comparing against a shifting target.

**Bug caught during development, worth documenting:** the first
implementation reconstructed "everything in the original dataset that
is NOT in the golden test set" by matching row *content* after a
CSV round-trip (a merge/anti-join). This silently failed for most rows
— floating-point values lose just enough precision in CSV
serialisation that an "exact match" no longer holds — so the training
portion ballooned back up toward the full dataset instead of excluding
the golden rows (caught because `n_total_training_rows` came out as
5002 instead of the expected ~4119, and a promoted model's suspiciously
high 0.994 golden-set ROC-AUC turned out to be data leakage: golden rows
had leaked back into training). Fixed by persisting the golden set's
original row *indices* instead and reconstructing the training portion
with `full_df.drop(index=golden_indices)` — exact regardless of float
precision. `test_retrain_pipeline_dryrun.py` asserts the split is exact
and non-overlapping on every run specifically to catch a regression of
this bug.

## Capture: the missing piece this pipeline depends on

Nothing wrote completed-ride outcomes anywhere retrainable before this.
Added: `rideshare_api/training_capture_service.py` (Firestore Admin SDK
write to `training_candidates`, same graceful-degradation pattern as
`cost_share_service.py`) and a new endpoint,
`POST /users/{user_id}/training-candidate`, in `main.py`.

**One Flutter change still needed** to actually start collecting real
data: `frontend/rideshare_app/lib/screens/rate_ride_screen.dart` already
updates the rated user's stats in Firestore right after a rating is
submitted (see its Firestore write around where `avgRating`,
`completedTrips`, `cancellationRate`, `complaintCount`, `acceptanceRate`
are read from `ratedUserData`). Right after that existing write
succeeds, add one API call:

```dart
await http.post(
  Uri.parse('$apiBaseUrl/users/$ratedUserId/training-candidate'),
  headers: {'Content-Type': 'application/json'},
  body: jsonEncode({
    'ride_id': widget.rideId,
    'avg_rating': updatedAvgRating,
    'completed_trips': updatedCompletedTrips,
    'cancellation_rate': updatedCancellationRate,
    'sentiment_score': sentimentScore,
    'complaint_count': updatedComplaintCount,
    'account_age_days': accountAgeDays,
    'acceptance_rate': updatedAcceptanceRate,
  }),
);
```

Fire-and-forget is fine here (don't block the rating UX on it, and don't
surface a failure to the user) — the endpoint already degrades
gracefully server-side if Firestore capture is unavailable.

## Running it

```bash
cd retraining_pipeline

# report how many unconsumed candidates exist
python3 retrain_trust_model.py --check

# run the full pipeline (only proceeds past the 100-record trigger)
python3 retrain_trust_model.py --run

# run regardless of the trigger (testing / demonstration)
python3 retrain_trust_model.py --run --force

# regression test — no live Firestore needed
python3 test_retrain_pipeline_dryrun.py
```

## Verification performed

Ran `test_retrain_pipeline_dryrun.py` end-to-end against the real
5,000-row dataset and the real production model, with 120 synthetic
(but realistic — sampled from the real training-portion distribution)
candidates standing in for live Firestore data (this sandboxed
environment's network proxy blocks live Firestore access, the same
limitation hit earlier for `cost_share_service.py` — confirmed working
from the user's own machine instead there, and the same is expected to
hold here once real candidates exist):

- Golden test set: exactly 1000 rows, 4000 in the training portion, 0
  overlap — confirmed by assertion, not just eyeballing.
- Filter stage correctly dropped 1 of 120 synthetic candidates
  (insufficient history) and kept 119.
- RandomizedSearchCV completed (best CV ROC-AUC 0.9766).
- New model on the golden test set: accuracy 0.914, F1 0.9442, ROC-AUC
  0.9774.
- Current production model on the same golden test set: accuracy
  0.926, F1 0.9530, ROC-AUC 0.9733.
- **Not promoted** — new F1 (0.9442) fell more than the 0.005 tolerance
  below current F1 (0.9530), despite a slightly higher ROC-AUC. This is
  the correct, expected outcome for this specific synthetic batch (120
  rows randomly resampled from the *training* distribution add little
  new signal and mostly just dilute a well-tuned model) — the point of
  this run was to prove the rejection path works and leaves the
  production model untouched, not to force a promotion. Confirmed via
  checksum: `trust_model_xgb.pkl` and `trust_scaler.pkl` were bit-for-bit
  identical before and after the run.

This exercised both branches of the deploy-if-better decision honestly
— it would have been easy to only demonstrate the "promotes" case, but
the "correctly declines to promote" case is the one that actually proves
the safety gate works.
