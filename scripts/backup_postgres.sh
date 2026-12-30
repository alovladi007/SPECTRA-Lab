#!/usr/bin/env bash
# Postgres backup (Session 6.3).
#
# Runs pg_dump against $DATABASE_URL, gzips the output, uploads to
# s3://$BACKUP_BUCKET/postgres/$(date +%Y/%m/%d)/<host>-<unix>.sql.gz,
# then pushes a backup_last_success_timestamp_seconds metric to
# Pushgateway so the BackupStale alert can fire if a backup is missed.
#
# Used by:
#   - k8s/base/backup/postgres-backup-cronjob.yaml (production)
#   - manual: scripts/backup_postgres.sh on an operator workstation
#
# Required env:
#   DATABASE_URL      postgresql://user:pass@host:port/db
#   BACKUP_BUCKET     name of the offsite bucket (separate from app bucket)
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or instance role on AWS)
#
# Optional env:
#   BACKUP_S3_ENDPOINT      e.g. http://minio:9000 (omit on real AWS)
#   PUSHGATEWAY_URL         e.g. http://pushgateway:9091
#   BACKUP_PREFIX           default: postgres
#   BACKUP_KEEP_DAYS        default: 30 (informational; lifecycle-driven)
#
# A failed dump or upload exits nonzero before any metric is sent.
# A telemetry outage leaves a stale metric and a warning. The scheduler
# should not repeat an already completed backup to retry a metric.

set -euo pipefail

: "${DATABASE_URL:?DATABASE_URL is required}"
: "${BACKUP_BUCKET:?BACKUP_BUCKET is required}"

PREFIX="${BACKUP_PREFIX:-postgres}"
ENDPOINT_OPT=""
if [[ -n "${BACKUP_S3_ENDPOINT:-}" ]]; then
    ENDPOINT_OPT="--endpoint-url=${BACKUP_S3_ENDPOINT}"
fi

ts="$(date -u +%Y%m%dT%H%M%SZ)"
ymd="$(date -u +%Y/%m/%d)"
host="$(hostname -s 2>/dev/null || echo unknown)"
key="${PREFIX}/${ymd}/${host}-${ts}.sql.gz"

# Alpine's BusyBox mktemp requires XXXXXX at the end of each template.
# The uploaded object names carry the extensions independently.
tmpfile="$(mktemp /tmp/spectra-pgdump.XXXXXX)"
trap 'rm -f "$tmpfile"' EXIT

echo "[backup] pg_dump → ${tmpfile}"
# -Fc would let us pg_restore selectively; plain SQL is simpler to grep
# and resurrect by hand from a backup tarball if everything else burns.
# Tradeoff: restoring takes a psql -f rather than a parallel pg_restore.
pg_dump --no-owner --no-privileges --clean --if-exists "$DATABASE_URL" \
    | gzip -9 > "$tmpfile"

bytes="$(wc -c < "$tmpfile" | tr -d ' ')"
echo "[backup] dump size: ${bytes} bytes"

echo "[backup] uploading to s3://${BACKUP_BUCKET}/${key}"
aws s3 cp ${ENDPOINT_OPT} "$tmpfile" "s3://${BACKUP_BUCKET}/${key}" \
    --content-type application/gzip

# Also write a sentinel pointer at a stable key so quarterly restore
# tests + monitors don't have to enumerate the date-prefixed tree.
sentinel="$(mktemp /tmp/spectra-pgdump-last.XXXXXX)"
trap 'rm -f "$tmpfile" "$sentinel"' EXIT
{
    echo "key=${key}"
    echo "bytes=${bytes}"
    echo "unix=$(date -u +%s)"
    echo "iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$sentinel"
aws s3 cp ${ENDPOINT_OPT} "$sentinel" "s3://${BACKUP_BUCKET}/${PREFIX}/last_success.txt" \
    --content-type text/plain

# Push the success timestamp metric — Prometheus's BackupStale alert
# (infra/prometheus/alerts.yml) reads this; absence == "alert fires".
if [[ -n "${PUSHGATEWAY_URL:-}" ]]; then
    if cat <<EOF | curl --silent --show-error --fail-with-body --max-time 10 \
        --data-binary @- \
        "${PUSHGATEWAY_URL%/}/metrics/job/spectra_backup/target/postgres"
# TYPE backup_last_success_timestamp_seconds gauge
backup_last_success_timestamp_seconds $(date -u +%s)
# TYPE backup_size_bytes gauge
backup_size_bytes ${bytes}
EOF
    then
        echo "[backup] pushed success metrics"
    else
        echo "[backup] WARNING: upload completed but the metric push failed" >&2
    fi
else
    echo "[backup] PUSHGATEWAY_URL unset — skipping metric push"
fi

echo "[backup] complete: s3://${BACKUP_BUCKET}/${key}"
