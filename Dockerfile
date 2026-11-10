# Retraining pipeline image, run as a Cloud Run Job.
# Python 3.12 and the pinned libraries match the Colab environment in
# which trust-v2.0 was trained, so the pipeline reproduces it exactly.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY trust_data.py label_formula.py model_store.py retrain_trust_model.py ./
# trust-v2.0: installed as the production model the first time the job runs
COPY baseline/ ./baseline/

# Runs only if at least 100 validated records are waiting; otherwise exits at once.
ENTRYPOINT ["python", "retrain_trust_model.py", "--run"]
