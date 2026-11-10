# Trust Model Retraining Pipeline (version 2)

Retrains the Trust Prediction Model when enough new rated-ride records have
been collected, and replaces the production model only if the new one passes a
fixed promotion rule.

## Files

| File | Purpose |
|---|---|
| `retrain_trust_model.py` | The pipeline (9 stages, below) |
| `trust_data.py` | Base dataset, the 13 features and the 60/20/20 split, copied from `trust_model_v2.0.ipynb` |
| `label_formula.py` | Proxy trust label for new records (the dataset's own formula, without noise) |
| `model_store.py` | Storage: a local folder, or a Cloud Storage bucket when `MODEL_BUCKET` is set |
| `baseline/` | `trust-v2.0` model, scaler and manifest: the starting production model |
| `test_retrain_pipeline.py` | 22 offline checks (23 with `--full`) |
| `Dockerfile`, `requirements.txt` | Image for the Cloud Run Job; library versions match Colab |
| `_v1_archive/` | Pipeline version 1 (September 2026) and its run history, kept for the record |

## Stages

| # | Stage | What happens |
|---|---|---|
| 1 | Export | Unconsumed `training_candidates` documents are read from Firestore |
| 2 | Validate | Missing or non-numeric values, out-of-range values and users with no completed trip are removed; duplicates of the same (user, ride) are reduced to one |
| 3 | Trigger | The run continues only if at least **100 validated** records remain |
| 4 | Label | Proxy label from `label_formula.py` |
| 5 | Retrain | 12,000 base training rows + new records; SMOTE and RobustScaler inside each of 5 CV folds; RandomizedSearchCV, 60 candidates, same search space as the notebook |
| 6 | Evaluate | On the fixed 4,000-record golden test set |
| 7 | Version | Candidate saved as `trust-v2.0-rN` (model, scaler, manifest), promoted or not |
| 8 | Compare | Current production model evaluated on the same golden set |
| 9 | Deploy | Promoted only if it passes the promotion rule |

## Promotion rule

A candidate becomes the production model only if both hold:

1. its ROC-AUC is at least the current production model's, and
2. neither its ROC-AUC nor its F1 is more than 0.005 below the best value any
   production model has reached.

Rule 1 means production ROC-AUC can never decrease. Rule 2 compares with a
fixed high-water mark, so small F1 losses cannot accumulate over several runs.

## Golden test set

The 4,000-record test split of the notebook. It is regenerated from seed 42 on
every run and checked against a stored SHA-256 fingerprint; if the data ever
differ, the run stops before training. `trust-v2.0` scores accuracy 0.9163 and
ROC-AUC 0.9734 on it, the same as in Colab.

## Reproducibility

With no new records, the pipeline's training step rebuilds `trust-v2.0`
exactly: the same hyperparameters and identical predictions on all 4,000
golden records (`python test_retrain_pipeline.py --full`).

## Running locally

```bash
cd ~/development/RP/retraining_pipeline
source ../rideshare_api/venv/bin/activate
pip install -r requirements.txt

python test_retrain_pipeline.py          # offline tests, about 2 minutes
python retrain_trust_model.py --check    # how many validated records are waiting
python retrain_trust_model.py --run      # retrain if at least 100 are waiting
```

Without `MODEL_BUCKET`, models and state are written to `./store`
(`store/models/trust/current`, `store/models/trust/versions`,
`store/pipeline/pipeline_state.json`). The API's own `models/` folder is not
changed by local runs.

## Limitations

- **Proxy labels.** No observed trust outcome exists, so new records are
  labelled by the same formula that labelled the original dataset. Retraining
  therefore adds no information the formula does not already contain; in tests
  with 120 to 300 synthetic records, candidate and current models differed by
  less than 0.001 ROC-AUC, which is within noise. The pipeline demonstrates the
  mechanism of continuous learning; learning from real outcomes needs an
  observed label.
- **Trust model only.** The ride matching and cost models are not retrained.
  The ride matching model was trained on trust scores from `trust-v2.0`; a
  promoted trust model with a clearly different score distribution would call
  for retraining it as well.
- **Synthetic base data.** The 12,000 base rows are synthetic.
