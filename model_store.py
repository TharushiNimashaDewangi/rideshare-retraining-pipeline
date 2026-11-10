"""
model_store.py
─────────────────────────────────────────────────────────────
Where the pipeline keeps models and its state.

Two interchangeable back ends with the same four methods:

  LocalStore(directory)   files on disk; used for development and tests
  GCSStore(bucket)        a Google Cloud Storage bucket; used when the
                          pipeline runs as a Cloud Run Job, whose own
                          disk is discarded after every run

Selected by the MODEL_BUCKET environment variable (see get_store).

Layout (identical in both back ends):
  models/trust/current/                  the production model:
      trust_model_xgb.pkl, trust_scaler.pkl, trust_model_manifest.json
  models/trust/versions/<version>/       every candidate ever trained,
                                         promoted or not (same 3 files)
  pipeline/pipeline_state.json           run history and best metrics
─────────────────────────────────────────────────────────────
"""
import os
from pathlib import Path

CURRENT_PREFIX = "models/trust/current"
VERSIONS_PREFIX = "models/trust/versions"
STATE_KEY = "pipeline/pipeline_state.json"
MODEL_FILES = ("trust_model_xgb.pkl", "trust_scaler.pkl", "trust_model_manifest.json")


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.description = f"local directory {self.root}"

    def exists(self, key: str) -> bool:
        return (self.root / key).is_file()

    def read_bytes(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def write_bytes(self, key: str, data: bytes) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)                      # atomic on the same disk

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())


class GCSStore:
    def __init__(self, bucket_name: str):
        from google.cloud import storage           # imported lazily: not needed locally
        self._bucket = storage.Client().bucket(bucket_name)
        self.description = f"gs://{bucket_name}"

    def exists(self, key: str) -> bool:
        return self._bucket.blob(key).exists()

    def read_bytes(self, key: str) -> bytes:
        return self._bucket.blob(key).download_as_bytes()

    def write_bytes(self, key: str, data: bytes) -> None:
        self._bucket.blob(key).upload_from_string(data)

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self._bucket.list_blobs(prefix=prefix))


def get_store(local_dir=None):
    """GCS when MODEL_BUCKET is set, otherwise a local directory."""
    bucket = os.getenv("MODEL_BUCKET", "").strip()
    if bucket:
        return GCSStore(bucket)
    return LocalStore(local_dir or Path(__file__).resolve().parent / "store")
