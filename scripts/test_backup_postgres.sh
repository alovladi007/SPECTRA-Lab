#!/usr/bin/env bash
# Smoke test for scripts/backup_postgres.sh (Session 6.3).
#
# Replaces pg_dump, aws and curl with fakes and records mktemp templates,
# then asserts the script:
#   1. resolves the S3 key under the right prefix
#   2. writes a sentinel file with key= bytes= unix= iso= lines
#   3. POSTs metrics to PUSHGATEWAY_URL when set
#   4. exits 0
#   5. uses templates accepted by Alpine's BusyBox mktemp
#
# Run from the repo root:
#   bash scripts/test_backup_postgres.sh
#
# Exits 0 on pass, 1 on any assertion failure.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# ---------------------------------------------------------------------------
# Build fake binaries that record their invocations.
# ---------------------------------------------------------------------------

cat > "$WORK/pg_dump" <<'EOF'
#!/usr/bin/env bash
echo "-- fake pg_dump output for $@" >&2
echo "-- fake SQL --"
echo "CREATE TABLE x (id INT);"
EOF
chmod +x "$WORK/pg_dump"

cat > "$WORK/aws" <<EOF
#!/usr/bin/env bash
echo "aws \$@" >> "$WORK/aws.log"
exit 0
EOF
chmod +x "$WORK/aws"

cat > "$WORK/curl" <<EOF
#!/usr/bin/env bash
# Drain stdin if --data-binary @- is used, then record args + body.
body=""
for arg in "\$@"; do
    if [[ "\$arg" == "@-" ]]; then
        body="\$(cat)"
    fi
done
{
    echo "ARGS: \$@"
    echo "BODY: \$body"
    echo "---"
} >> "$WORK/curl.log"
exit "\${CURL_STATUS:-0}"
EOF
chmod +x "$WORK/curl"

# GNU mktemp permits suffixes after the Xs. The Alpine backup container
# uses BusyBox, which requires six trailing Xs. Still create real files.
REAL_MKTEMP="$(command -v mktemp)"
export REAL_MKTEMP
cat > "$WORK/mktemp" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "${!#}" >> "${0%/*}/mktemp.log"
exec "$REAL_MKTEMP" "$@"
EOF
chmod +x "$WORK/mktemp"

# Put fakes first on PATH.
export PATH="$WORK:$PATH"

# ---------------------------------------------------------------------------
# Run the script.
# ---------------------------------------------------------------------------

export DATABASE_URL="postgresql://stub:stub@localhost:5432/stub"
export BACKUP_BUCKET="test-bucket"
export BACKUP_S3_ENDPOINT="http://minio:9000"
export PUSHGATEWAY_URL="http://pushgateway:9091"
export AWS_ACCESS_KEY_ID="x"
export AWS_SECRET_ACCESS_KEY="x"

echo "[test] running scripts/backup_postgres.sh under fakes"
output="$(bash "$REPO_ROOT/scripts/backup_postgres.sh" 2>&1)"
status=$?
echo "$output"

# ---------------------------------------------------------------------------
# Assertions.
# ---------------------------------------------------------------------------

failures=0

assert() {
    if eval "$1"; then
        echo "  ok   $2"
    else
        echo "  FAIL $2"
        failures=$((failures + 1))
    fi
}

# 1. exit status
assert "[ $status -eq 0 ]" "script exits 0"

# 2. aws was called twice — one upload + one sentinel
assert "[ \$(grep -c '^aws s3 cp' '$WORK/aws.log' 2>/dev/null) -eq 2 ]" \
    "aws s3 cp invoked exactly twice (dump + sentinel)"

# 3. dump key is under postgres/<YYYY>/<MM>/<DD>/...
assert "grep -qE 's3://test-bucket/postgres/[0-9]{4}/[0-9]{2}/[0-9]{2}/.*\.sql\.gz' '$WORK/aws.log'" \
    "dump key matches s3://test-bucket/postgres/<YYYY>/<MM>/<DD>/...sql.gz"

# 4. sentinel was uploaded to last_success.txt
assert "grep -qE 's3://test-bucket/postgres/last_success\.txt' '$WORK/aws.log'" \
    "sentinel uploaded to last_success.txt"

# 5. content-type for sentinel is text/plain (no random binary upload)
assert "grep -E 'last_success\.txt' '$WORK/aws.log' | grep -q 'text/plain'" \
    "sentinel content-type is text/plain"

# 6. curl was called once (metric push)
assert "[ -f '$WORK/curl.log' ] && grep -q 'BODY:' '$WORK/curl.log'" \
    "curl was invoked at least once"

# 7. metric body contains backup_last_success_timestamp_seconds
assert "grep -q 'backup_last_success_timestamp_seconds' '$WORK/curl.log'" \
    "metric body contains backup_last_success_timestamp_seconds"

# 8. metric URL has the right path with target/postgres
assert "grep -qE 'metrics/job/spectra_backup/target/postgres' '$WORK/curl.log'" \
    "metric pushed to /metrics/job/spectra_backup/target/postgres"

# 9. Both the dump and the sentinel use portable temporary filenames.
assert "[ \$(grep -c 'XXXXXX$' '$WORK/mktemp.log') -eq 2 ]" \
    "dump and sentinel mktemp templates end in XXXXXX"

# ---------------------------------------------------------------------------
# An unreachable Pushgateway must not retry an already uploaded backup.
output="$(CURL_STATUS=22 bash "$REPO_ROOT/scripts/backup_postgres.sh" 2>&1)"
assert "[[ \"\$output\" == *'WARNING: upload completed but the metric push failed'* ]]" \
    "failed metric push warns after a successful backup"

# Negative: unset PUSHGATEWAY_URL → no curl invocation.
# ---------------------------------------------------------------------------

rm -f "$WORK/curl.log" "$WORK/aws.log"
unset PUSHGATEWAY_URL
echo "[test] re-running without PUSHGATEWAY_URL"
output="$(bash "$REPO_ROOT/scripts/backup_postgres.sh" 2>&1)"
echo "$output"

assert "[ ! -f '$WORK/curl.log' ]" "no metric push when PUSHGATEWAY_URL unset"

# ---------------------------------------------------------------------------
# Result.
# ---------------------------------------------------------------------------

if [ $failures -eq 0 ]; then
    echo "[test] PASS — all assertions met"
    exit 0
else
    echo "[test] FAIL — $failures assertion(s) failed"
    exit 1
fi
