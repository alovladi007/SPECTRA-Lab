# Data retention & archival (Session 6.2)

The platform deletes old telemetry, audit logs, and exported reports on
a nightly schedule. The single source of truth for the policy table is
[`services/analysis/app/tasks/retention.py`](../../services/analysis/app/tasks/retention.py)
— this document explains *why* and *how to operate it*.

## Policy table

| What | Where | Retained for | Owned by |
| --- | --- | --- | --- |
| Recipes / runs / results | DB hot tables | Forever | n/a |
| Per-row telemetry (cvd / diffusion / oxidation / implant / rtp) | DB | 365 days | retention beat job |
| audit_logs | DB | 7 years (2 555 days) | retention beat job |
| Telemetry blobs (`telemetry/` prefix) | Object store | 90 days hot tier | bucket lifecycle + beat job (defensive) |
| Export files (`exports/` prefix) | Object store | 7 days | bucket lifecycle + beat job (defensive) |
| Telemetry blobs cold tier | Object store | 5 years | **deferred** — see below |

The two prefix-level lifecycle rules ship in
[`infra/minio/lifecycle.json`](../../infra/minio/lifecycle.json) and the
beat job sweeps the same prefixes nightly so retention still works
against backends that ignore lifecycle policies (cheaper MinIO setups,
some on-prem S3-compat). When the bucket lifecycle works, the beat job
finds nothing — that's the expected steady state.

## Schedule

Defined in
[`services/analysis/app/tasks/celery_app.py`](../../services/analysis/app/tasks/celery_app.py)
under `beat_schedule`:

```python
"nightly-retention-sweep": {
    "task": "app.tasks.retention.nightly_retention_sweep",
    "schedule": crontab(hour=2, minute=30),
},
```

Fires at 02:30 UTC daily. Runtime is ad-hoc; grows with row counts.

## Dry-run flag

`RETENTION_DRY_RUN` (env var, default `"true"`) gates the destructive
path. **Only the literal string `"false"` flips it off** — anything else
(unset, `"0"`, `"no"`, `"FALSE"`, typos) leaves dry-run engaged. This is
intentional: a misconfigured deploy should never silently delete prod
data.

In dev (`docker-compose.yml`), the default is `"true"`. To run the
nightly sweep destructively in staging or prod, set:

```env
RETENTION_DRY_RUN=false
```

When dry-run is engaged, the job:
- counts what would be affected,
- logs `retention: <key> — DRY RUN, would delete N rows ...`,
- returns without modifying any data.

When dry-run is off, the job:
- counts what would be affected,
- logs `retention: <key> — deleted N rows ...` at WARNING level,
- DELETEs the eligible rows.

Both paths emit the same per-policy summary to logs, so a beat run that
silently failed (because a worker was down, say) is detectable by the
absence of these lines in Loki/CloudWatch.

## Kill switch

Three admin-only endpoints on the analysis service:

| Method | Path | Effect |
| --- | --- | --- |
| `GET`  | `/api/v1/admin/retention/status`  | returns `dry_run`, `paused`, full policy list |
| `POST` | `/api/v1/admin/retention/pause`   | sets Redis key `retention:paused = "1"` |
| `POST` | `/api/v1/admin/retention/resume`  | deletes the Redis key |

Each retention beat task checks the Redis key first and exits early
with `status="paused"` when set. The pause is best-effort: if Redis is
unreachable the job logs a warning and proceeds. This is the right
default — Redis-down should not block a backup-staleness alert from
clearing.

The kill switch is the lever to pull during incident response when
you've discovered something destructive in flight. To pause:

```bash
curl -X POST -H "Authorization: Bearer $ADMIN_JWT" \
     https://api.spectra.example/api/v1/admin/retention/pause
```

Resume the same way at `/resume`. State persists until cleared — beat
restarts won't accidentally undo it.

## Cold tier (5-year Glacier) — deferred

The build plan calls for telemetry blobs to transition to a cold tier
(Glacier on AWS, equivalent on other backends) at 90 days, then expire
at 5 years. We have NOT implemented this in 6.2 because:

1. MinIO doesn't have a Glacier-equivalent storage class — the rule
   would no-op on the dev stack and produce confusing dual semantics.
2. AWS-side this is a **bucket-level lifecycle rule**, not application
   code. When the platform deploys to AWS in Phase 9, add to
   `infra/minio/lifecycle.json` (or its AWS counterpart):

   ```json
   {
       "ID": "transition-telemetry-to-glacier-after-90d",
       "Status": "Enabled",
       "Filter": {"Prefix": "telemetry/"},
       "Transitions": [
           {"Days": 90, "StorageClass": "GLACIER"}
       ],
       "Expiration": {"Days": 1825}
   }
   ```

   Then drop the existing `expire-telemetry-blobs-after-90d` rule (the
   transition replaces it).

Tracking: this lives in the Phase 9 deployment runbook backlog.

## Restoring deleted data

Don't. The whole point is bounded growth. If a row was incorrectly
deleted by a flipped `RETENTION_DRY_RUN`, restore from the nightly
Postgres backup (Session 6.3). For object-store data, expired
telemetry blobs are gone — there is no Glacier fallback in the dev
stack.

If a deploy goes badly:
1. Pause retention via the admin endpoint (above).
2. Diagnose what was deleted from logs (`kubectl logs -l app=celery-worker | grep retention:`).
3. Restore the affected tables from `pg_restore`.
4. Resume retention.

## Testing

[`services/shared/tests/test_retention.py`](../../services/shared/tests/test_retention.py)
covers:

- dry-run mode does NOT delete eligible rows
- dry-run is the default when `RETENTION_DRY_RUN` is unset
- dry-run is only disabled by the literal string `"false"`
- apply mode deletes only eligible rows (not rows within the window)
- apply mode with no eligible rows is a no-op
- the kill switch makes `run_retention()` exit with `status="paused"`
- `run_retention(only=...)` filters to a single policy
- the policy table itself is well-formed
