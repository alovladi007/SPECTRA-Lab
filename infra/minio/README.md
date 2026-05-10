# MinIO bootstrap (Session 6.1)

Bucket layout the codebase uses, all under the bucket named in `MINIO_BUCKET`
(`spectra-lab` by default):

| Prefix         | Producer                                              | Lifecycle |
| -------------- | ----------------------------------------------------- | --------- |
| `models/`      | `services/analysis/app/ml/vm/model_registry.py`       | retained  |
| `models/pc/`   | `services/process_control/app/mlops/model_registry.py`| retained  |
| `telemetry/`   | CVD/diffusion/oxidation Celery tasks (raw blobs)      | 90 days   |
| `exports/`     | CSV/Parquet exports from API endpoints + Celery tasks | 7 days    |
| `eln/`         | LIMS ELN attachments / signature blobs                | retained  |

`lifecycle.json` is applied by the `minio-init` compose service on first
boot via `mc ilm import`. The same JSON works against real AWS S3 — apply
with:

    aws s3api put-bucket-lifecycle-configuration \
        --bucket "$BUCKET" \
        --lifecycle-configuration file://infra/minio/lifecycle.json
