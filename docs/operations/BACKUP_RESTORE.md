# Backup & restore (Session 6.3)

## What gets backed up

| Target | Mechanism | Schedule | Where it lands |
| --- | --- | --- | --- |
| Postgres | `pg_dump --clean --if-exists \| gzip` | 03:00 UTC daily | `s3://${BACKUP_BUCKET}/postgres/<YYYY>/<MM>/<DD>/<host>-<unix>.sql.gz` |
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

With the test dependencies, PostgreSQL binaries and a non-root account, run
`python -m research.tests.check_backup_recovery`. Set
`SPECTRA_TEST_PG_BIN` if the binaries are outside PATH. The exercise uses
an isolated database and local storage in place of the cloud CLI. It checks
cross-tenant data, RLS, identity sequences, interrupted uploads, SQL rollback
and rejection of truncated archives. Schedule a separate test of real object
storage, retention, encryption and the restore procedure before release.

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

For the dev stack, run the same script directly:

```bash
DATABASE_URL=postgresql://spectra:$POSTGRES_PASSWORD@localhost:5435/spectra \
BACKUP_BUCKET=spectra-lab-backups \
BACKUP_S3_ENDPOINT=http://localhost:9000 \
AWS_ACCESS_KEY_ID=$MINIO_ROOT_USER \
AWS_SECRET_ACCESS_KEY=$MINIO_ROOT_PASSWORD \
PUSHGATEWAY_URL=http://localhost:9091 \
scripts/backup_postgres.sh
```

## Restore

The restore script is intentionally **not** wrapped in a CronJob — it's
destructive, it requires `ALLOW_DESTRUCTIVE=yes`, and it needs an
operator's eyes on the target URL.

### Restore the most recent backup to a fresh DB

```bash
# 1. Provision a fresh Postgres instance. Don't restore on top of prod.
# 2. Restore the most recent backup (last_success.txt points at it).

ALLOW_DESTRUCTIVE=yes \
TARGET_DATABASE_URL=postgresql://spectra:$PASSWORD@db-restore:5432/spectra \
BACKUP_BUCKET=spectra-lab-backups \
BACKUP_S3_ENDPOINT=https://s3.amazonaws.com \
AWS_ACCESS_KEY_ID=$BACKUP_KEY \
AWS_SECRET_ACCESS_KEY=$BACKUP_SECRET \
scripts/restore_postgres.sh
```

### Restore a specific older backup

```bash
ALLOW_DESTRUCTIVE=yes \
BACKUP_KEY=postgres/2026/05/09/db-1715299200.sql.gz \
TARGET_DATABASE_URL=... \
BACKUP_BUCKET=spectra-lab-backups \
scripts/restore_postgres.sh
```

### Verifying the restore

After the script returns:

```bash
psql "$TARGET_DATABASE_URL" -c "
    SELECT count(*) AS users        FROM users;
    SELECT count(*) AS organizations FROM organizations;
    SELECT count(*) AS runs          FROM runs;
    SELECT count(*) AS audit_logs    FROM audit_logs;
    SELECT max(timestamp) AS most_recent_audit FROM audit_logs;
    SELECT version FROM alembic_version;
"
```

The `alembic_version` row should match a migration revision that
exists in the codebase at the moment of the dump. If it doesn't, the
restored DB needs `alembic upgrade head` before it can serve traffic.

### Restore the MinIO bucket

```bash
# Point mc at both ends:
mc alias set src https://minio-backup.example.com $BACKUP_KEY $BACKUP_SECRET
mc alias set dst http://minio.spectra-lab.svc:9000  $APP_KEY    $APP_SECRET

# Mirror in reverse — backup → primary.
mc mirror --remove --overwrite src/spectra-lab-backup dst/spectra-lab
```

`--remove` ensures the primary becomes an exact copy of the backup
(any object that exists in primary but not in backup is deleted). To
restore only specific paths, drop `--remove` and use `--include` /
`--exclude` glob filters.

## Quarterly restore test

The build plan calls for a **quarterly** verification that backups
are actually restorable. The procedure:

1. Spin up a throwaway Postgres instance (`postgres:15-alpine`,
   `kubectl apply -f restore-test-pg.yaml`).
2. Run `scripts/restore_postgres.sh` against it pointed at the most
   recent backup.
3. Run the verification SQL above.
4. Run `alembic upgrade head` against the restored DB and confirm it
   returns 0 (no pending migrations means schema matches the dump).
5. Tear down the throwaway instance.
6. File the result in the runbook tracker (date, restore size,
   total time, any anomalies).

This should be **scheduled as a recurring routine** so it cannot be
forgotten. If running on Claude Code, use the `/schedule` skill to
create a quarterly task that pages an operator. The build plan
explicitly calls this out.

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
4. **Disk space**: `kubectl exec -it postgres-0 -- df -h`. pg_dump
   streams through gzip but momentarily holds the temp file before
   upload — out-of-disk fails the dump silently.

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
