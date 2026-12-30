#!/usr/bin/env bash
# Postgres restore — counterpart to scripts/backup_postgres.sh
# (Session 6.3).
#
# Fully downloads and decompresses a gzipped pg_dump before starting psql
# against $TARGET_DATABASE_URL. By default uses last_success.txt to find
# the most recent backup; can be pointed at a specific S3 key with
# BACKUP_KEY=<key>.
#
# Required env:
#   TARGET_DATABASE_URL   where to restore TO. NEVER set this to a
#                         live production DB — use a fresh DB instance.
#   BACKUP_BUCKET         the offsite bucket
#
# Optional env:
#   BACKUP_S3_ENDPOINT    e.g. http://minio:9000
#   BACKUP_KEY            specific key to restore; otherwise reads
#                         last_success.txt for the most recent
#   BACKUP_PREFIX         default: postgres
#   ALLOW_DESTRUCTIVE     "yes" to confirm. Refuses to run otherwise.
#   TMPDIR                trusted local storage with space for the uncompressed
#                         SQL dump (default: /tmp). Temporary files are private.
#
# Exit 0 on success; non-zero on any failure (the script does NOT
# fall through to a partial restore — set -e is on).
#
# Usage:
#   ALLOW_DESTRUCTIVE=yes \
#   TARGET_DATABASE_URL=postgresql://spectra:pw@db-restore:5432/spectra \
#   BACKUP_BUCKET=spectra-backups \
#   scripts/restore_postgres.sh
#
# To restore a specific older backup:
#   BACKUP_KEY=postgres/2026/05/09/db-1715299200.sql.gz scripts/restore_postgres.sh

set -euo pipefail

: "${TARGET_DATABASE_URL:?TARGET_DATABASE_URL is required}"
: "${BACKUP_BUCKET:?BACKUP_BUCKET is required}"

if [[ "${ALLOW_DESTRUCTIVE:-}" != "yes" ]]; then
    cat <<'EOF' >&2
restore_postgres.sh refuses to run without ALLOW_DESTRUCTIVE=yes.

Restoring with --clean --if-exists drops every table in the target
database before recreating them. If you point this at the wrong
database you will lose data with no undo.

To proceed, set ALLOW_DESTRUCTIVE=yes and re-run.
EOF
    exit 2
fi

PREFIX="${BACKUP_PREFIX:-postgres}"
ENDPOINT_OPT=""
if [[ -n "${BACKUP_S3_ENDPOINT:-}" ]]; then
    ENDPOINT_OPT="--endpoint-url=${BACKUP_S3_ENDPOINT}"
fi

umask 077
work="$(mktemp -d "${TMPDIR:-/tmp}/spectra-restore.XXXXXX")"
trap 'rm -f -- "$work/dump.sql" "$work/last_success.txt"; rmdir -- "$work"' EXIT

if [[ -z "${BACKUP_KEY:-}" ]]; then
    echo "[restore] resolving most recent backup from last_success.txt"
    sentinel="$work/last_success.txt"
    aws s3 cp ${ENDPOINT_OPT} "s3://${BACKUP_BUCKET}/${PREFIX}/last_success.txt" "$sentinel"
    BACKUP_KEY="$(grep '^key=' "$sentinel" | head -1 | cut -d= -f2)"
    if [[ -z "$BACKUP_KEY" ]]; then
        echo "[restore] last_success.txt did not contain a key= line; aborting" >&2
        exit 1
    fi
fi

echo "[restore] restoring s3://${BACKUP_BUCKET}/${BACKUP_KEY} → \$TARGET_DATABASE_URL"

# psql can commit on EOF before the shell sees a download or gzip error.
# Let pipefail verify both stages before opening the target connection.
aws s3 cp ${ENDPOINT_OPT} "s3://${BACKUP_BUCKET}/${BACKUP_KEY}" - \
    | gunzip > "$work/dump.sql"
if [[ ! -s "$work/dump.sql" ]]; then
    echo "[restore] empty SQL dump; aborting" >&2
    exit 1
fi
psql --single-transaction --set ON_ERROR_STOP=1 --no-psqlrc "$TARGET_DATABASE_URL" \
    < "$work/dump.sql"

echo "[restore] complete"
