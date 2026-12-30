# Backup & restore (Session 6.3)

## What gets backed up

| Target | Mechanism | Schedule | Where it lands |
| --- | --- | --- | --- |
| Postgres | `pg_dump --clean --if-exists \| gzip` | 03:00 UTC daily | `s3://${BACKUP_BUCKET}/postgres/<YYYY>/<MM>/<DD>/<host>-<UTC timestamp>.sql.gz` |
| MinIO bucket | `mc mirror --remove --overwrite` | 03:30 UTC daily | `s3://${MINIO_DEST_BUCKET}/...` (off-cluster) |

[Monitored deployments](../../k8s/monitoring/README.md) set
`PUSHGATEWAY_URL` for both jobs. The default overlays leave it empty.
A successful copy updates the timestamp when a gateway is configured.
If metric delivery fails, the job logs a warning and leaves the metric stale.
A failed copy stops before reporting success. `BackupStale` checks the age
of available timestamps. `MissingBackupTarget` also detects one absent
target when the other keeps succeeding.

The PostgreSQL job uses a dedicated libpq URL from
`postgres-backup-credentials/postgres-url`. Have the database owner verify
complete read access across tenants and sequences. The API role is restricted
by row-level security. A successful job alone cannot establish recoverability.

## Local recovery test

The restore script requires trusted temporary space for the entire
uncompressed SQL dump. It finishes the download and gzip check before
opening the connection. It then runs psql in a single transaction.
Only restore trusted dumps. A valid gzip stream does not establish provenance.

Run the drill as a non-root user with Python, Bash, gzip, curl and PostgreSQL 17.
Set `SPECTRA_TEST_PG_BIN` to the directory containing `initdb`, `pg_ctl`, `pg_dump` and `psql`.

```bash
SPECTRA_TEST_PG_BIN=/path/to/postgresql/17/bin python -m research.tests.check_backup_recovery
```

The drill creates a disposable loopback cluster with two databases. It runs the
real shell scripts, replacing only the AWS CLI with a local file copy. It checks
dump and upload failures, success metrics, SQL rollback and interrupted archives.
It also demonstrates missing application grants after restore, runs the operator
remediation twice and checks two tenant contexts, denied writes, identity
sequences and future grants. Test real storage, retention, encryption and
recovery separately before release.

## Where the backup bucket lives

In production this is **a separate AWS account** (or at least a
separate region) from the application bucket. The whole point is that
a "delete the prod bucket" incident doesn't take the backups with it.
The backup bucket should have:

- **Versioning enabled** — delete-protection in case the CronJob
  uploads a corrupted dump.
- **MFA delete enabled** — no operator can `s3 rm` it without 2FA.
- **Server-side encryption (SSE-S3 or KMS)** — at-rest encryption.
- **Lifecycle: transition to Glacier at 30 days, expire at 365** —
  cheap long tail. Adjust per your retention policy.
- **Bucket policy that forbids any principal except the backup
  CronJob's IAM role from writing**, and any principal except the
  restore-test routine from reading.

The application's MinIO instance is the source for `mc mirror` only;
it has no direct access to the backup bucket. This means a compromise
of the application doesn't trivially trash the backups — the attacker
would need to compromise the dedicated backup credentials too.

## Running a backup manually

If a scheduled job has failed and you need to take a backup right
now (e.g., before a risky migration):

```bash
# From an operator workstation with kubectl access:
kubectl -n spectra-lab-production create job --from=cronjob/postgres-backup \
    postgres-backup-manual-$(date +%s)

# Watch progress:
kubectl -n spectra-lab-production logs -l app=postgres-backup --tail=200 -f
```

For a development drill, use the dedicated backup URL and storage
credentials supplied through the test environment.

```bash
DATABASE_URL="${BACKUP_DATABASE_URL:?}" \
BACKUP_BUCKET=spectra-lab-backups \
BACKUP_S3_ENDPOINT=http://localhost:9000 \
PUSHGATEWAY_URL=http://localhost:9091 \
scripts/backup_postgres.sh
```

## Restore PostgreSQL

**Use a fresh, isolated database.** The dump contains drop statements. Do
not allow application traffic until the recovery checks pass. If any step
fails, keep the existing service and its credentials unchanged.

### Prepare the recovery target

1. Verify the archive source, trusted digest or backup inventory, timestamp
   and expected counts. A valid gzip stream only checks transport integrity.
2. Provision a dedicated recovery database owned by the migration identity.
   Only this identity should deploy objects in the `public` schema. Restore
   using that same identity because `pg_dump --no-owner` omits source ownership.
3. Provision `spectra_app` separately through the database administrator and
   secret manager. It needs `LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
   NOREPLICATION NOBYPASSRLS`, no role memberships and no database or schema
   creation rights. Keep backup and migration credentials separate. Cluster
   roles and passwords are outside a single-database dump.
4. Export `TARGET_DATABASE_URL` for the recovery owner, `RECOVERY_DATABASE`
   with the independently verified database name, and `BACKUP_BUCKET`. Use
   libpq URLs with a protected password file or managed authentication.
   Configure the AWS CLI for read-only access to the backup and export
   `BACKUP_S3_ENDPOINT` for a custom endpoint. Reserve trusted local
   `TMPDIR` space for the full SQL file.

### Load the dump

Confirm the host and database before setting `ALLOW_DESTRUCTIVE=yes`. An
unset `BACKUP_KEY` selects `last_success.txt`. To choose a specific archive,
replace the `unset` line with `export BACKUP_KEY='postgres/.../host-time.sql.gz'`
using the exact object key. Reserve this variable for the archive path.

```bash
(
  set -eu
  unset BACKUP_KEY
  test -n "$RECOVERY_DATABASE"
  test "$(psql -XAt -v ON_ERROR_STOP=1 "$TARGET_DATABASE_URL" -c 'SELECT current_database()')" = "$RECOVERY_DATABASE"
  ALLOW_DESTRUCTIVE=yes scripts/restore_postgres.sh
)
```

### Verify the restored schema and data

Check the restored revision against the backup's release. Compare counts and
the most recent audit timestamp with the recovery inventory using an authorized
identity with complete read visibility. A tenant-filtered count can be zero
even when the table contains data. The local row security setting below
stops a filtered query with an error. It cannot grant additional access.

```bash
psql -X -v ON_ERROR_STOP=1 "$TARGET_DATABASE_URL" <<'SQL'
BEGIN READ ONLY;
SET LOCAL row_security = off;
SELECT version_num FROM public.alembic_version;
SELECT count(*) AS organizations FROM public.organizations;
SELECT count(*) AS users FROM public.users;
SELECT count(*) AS runs FROM public.runs;
SELECT count(*), max(timestamp) AS most_recent_audit FROM public.audit_logs;
COMMIT;
SQL
```

If the restored revision predates the deployment, check the migration path
against [the migration procedure](../deployment/MIGRATIONS.md) before upgrading.
Stop on an unknown revision. An up-to-date Alembic revision does **not**
restore access. The dump omits object grants and default privileges, and
Alembic skips the already-applied grants in migration 0019.

### Restore application access

Run [restore_app_grants.sql](../../scripts/restore_app_grants.sql) explicitly
against the isolated target as its migration owner. The script checks the
database name, login restrictions, table ownership and forced tenant policies
before committing permissions in one transaction. It changes no login,
password or policy. Review unexpected schema differences instead of weakening
the checks.

```bash
psql -X -v ON_ERROR_STOP=1 -v restore_database="$RECOVERY_DATABASE" \
    -f scripts/restore_app_grants.sql "$TARGET_DATABASE_URL"
```

The script grants database connection, public schema usage, select, insert,
update and delete on application tables, and sequence usage and read access.
It refuses pre-existing write access to migration metadata. It excludes the Alembic table and
extension-owned objects. It restores the migration owner's defaults for future
tables and sequences in `public`. At revision 0025, `organizations`,
`implant_telemetry` and `rtp_telemetry` lack tenant RLS. Review access to
these tables separately. Check future migrations for tenant policies before
deploying them. The script assumes a trusted schema and does not audit every
policy expression or revoke pre-existing grants.

### Check the application identity before cutover

Set `RECOVERY_APP_URL` to the application login on the same restored database.
Choose two known, distinct organization UUIDs with samples. Check the target
and role, then check that the unscoped count is zero. Each scoped result must
contain only its expected organization and match its source count.

```bash
psql -X -v ON_ERROR_STOP=1 -v org_a="$ORG_A" -v org_b="$ORG_B" "$RECOVERY_APP_URL" <<'SQL'
SELECT current_database(), current_user;
SELECT count(*) AS unscoped FROM public.samples;
BEGIN READ ONLY;
SET LOCAL spectra.current_org_id = :'org_a';
SELECT organization_id, count(*) FROM public.samples GROUP BY organization_id;
ROLLBACK;
BEGIN READ ONLY;
SET LOCAL spectra.current_org_id = :'org_b';
SELECT organization_id, count(*) FROM public.samples GROUP BY organization_id;
ROLLBACK;
SQL
```

The application sets tenant context after authentication. Keep SQL credentials
within the trusted service. The context setting is not an independent identity
check. Exercise authenticated requests from both organizations and confirm
that each cannot read or modify the other's records. Reprovision the dedicated
backup role's read access and verify a new backup before directing traffic
to the restored service.

## Restore the MinIO bucket

Configure a read-only `src` alias for the backup and a `dst` alias for a
fresh, empty recovery bucket. Verify the endpoints and both bucket names.

```bash
mc mirror "src/$BACKUP_OBJECT_BUCKET" "dst/$RECOVERY_OBJECT_BUCKET"
```

Compare the recovered object inventory and checksums with the expected
versions before cutover. Use `--include` or `--exclude` for selected paths.
Avoid `--remove` on a populated destination because it can delete unrelated
objects.

## Quarterly restore test

Restore a trusted archive in a throwaway environment and follow the full
schema, access and tenant checks above. Verify object storage as well.
Record the backup timestamp, size, elapsed time, revision, counts and any
anomalies. Delete the disposable environment after collecting the results.

## Failure modes & runbook

### Alert: BackupStale

What this means: no successful backup metric has been pushed in 36+
hours.

Check, in order:
1. **Pushgateway uptime**: `curl -fs http://pushgateway:9091/-/healthy`.
   If down, restart it; the scraper recovers automatically when the
   pod comes back. The alert clears after the next successful job.
2. **CronJob status**: `kubectl -n spectra-lab-production get cronjob,job`. If
   recent jobs all failed, check the most recent pod's logs.
3. **Pod logs**: `kubectl -n spectra-lab-production logs job/postgres-backup-<jobname>`.
   Common failures and remediations:
   - `pg_dump: error: could not connect to server` → Postgres
     unreachable. Check the StatefulSet.
   - `aws: error: Access Denied` → IAM role / `backup-credentials`
     secret rotated without updating kustomize. Rotate again with the
     new keys.
   - `pg_dump: error: server version: 16; pg_dump version: 15` →
     image needs to match the DB. Bump `image: postgres:15-alpine`
     in the CronJob.
4. **Disk space**. Check storage for `/tmp` on the backup pod. The job
   stages the compressed dump there before uploading it. A full volume
   causes a failed job and no new success marker.

If you cannot recover within an hour, **raise an incident**. Manually
trigger a backup (recipe above) so the alert clears on the next scrape.

### Alert: BackupStale during deliberate maintenance

If you've intentionally paused backups (e.g., during a database
migration) and the alert is noisy:

```bash
# Silence the alert for 4 hours — Alertmanager web UI / amtool:
amtool silence add alertname=BackupStale --duration=4h \
    --comment "deferred for migration 0008"
```

Don't let silences outlast the pause. Set a calendar reminder.

## Configuration matrix

These names appear across multiple files; keep them in sync.

| Config | Where it lives | Used by |
| --- | --- | --- |
| `BACKUP_BUCKET` | `k8s/base/backup/kustomization.yaml` ConfigMap | `scripts/backup_postgres.sh`, both CronJobs |
| `MINIO_SOURCE_*`, `MINIO_DEST_*` | same ConfigMap | `minio-mirror-cronjob.yaml` |
| `PUSHGATEWAY_URL` | same ConfigMap | both CronJobs |
| `backup-credentials` and `postgres-backup-credentials` Secrets | cluster secret manager | postgres-backup |
| `minio-{source,dest}-credentials` Secrets | cluster secret manager | minio-mirror |
| `BackupStale` alert | `infra/prometheus/alerts.yml` | Prometheus/Alertmanager |
| Pushgateway scrape config | `infra/prometheus/prometheus.yml` | Prometheus |
| Pushgateway compose service | `docker-compose.yml` | dev stack |

If you rename the bucket, you must update at minimum the kustomize
ConfigMap and the production overlay. The script discovers it from
env, so the script itself doesn't change.
