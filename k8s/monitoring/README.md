# Optional monitoring in Kubernetes

The monitored overlays compose the existing application overlays with Prometheus,
Alertmanager, Pushgateway, Grafana and the Celery exporter. The default staging
and production overlays still work independently and leave metric pushes off.
Each analysis, LIMS and process-control pod gets its own scrape target through
a headless Service. No Kubernetes API token or discovery RBAC is needed.
The five Grafana dashboards, datasource and main alerts come directly from
`infra/`. Additional rules detect missing service targets, missing backup
targets even when the other backup succeeds, and Prometheus notification errors.

## Validate without a cluster

From the repository root, put Kustomize, Python with PyYAML and
`kubernetes-validate` on PATH. Metric tests use `promtool`. The exercise also requires Bash, curl, date,
prometheus, alertmanager and pushgateway. The checked configuration used
Kustomize 5.6, Kubernetes schemas 1.32, Prometheus 3.13.7, Alertmanager 0.35.1
and Pushgateway 1.11.4.

```sh
kustomize build k8s/overlays/monitored-staging > /dev/null
kustomize build k8s/overlays/monitored-production > /dev/null
promtool test rules infra/prometheus/alerts.test.yml
python scripts/test_monitoring_metrics.py
python scripts/verify_monitoring.py --schema 1.32.0 --exercise
make backup-check
bash scripts/test_backup_postgres.sh
```

The metric tests evaluate all dashboard queries and the Celery failure rule
against local time series fixtures. They also compare producer, worker and
exporter configuration across Compose and the rendered overlays.

The verifier checks resource references, namespace, dashboard identities,
selectors and both backup jobs. It starts local processes in a temporary
directory, redirects all scrapes and notifications to loopback, and shortens
the hold time of the missing-backup rule. It pushes a PostgreSQL timestamp,
requires a firing notification for MinIO only, runs just the MinIO metric
block, then requires resolution. It runs no backup, mirror or cluster command.
The separate backup script test stubs the database and object-store clients.

## Operator preparation

- Choose **one** overlay for the namespace. Staging uses `spectra-lab`.
  Production uses `spectra-lab-production`. Check the existing application's
  credentials, image versions, database, broker and destination buckets
  before rollout. Replace placeholder values. The existing MinIO mirror can
  remove objects at the destination. It needs a dedicated destination and
  an independent, versioned recovery copy.
- Create `monitoring-delivery` with the `webhook-url` key containing an approved
  HTTPS receiver for the Alertmanager webhook payload. Create
  `monitoring-grafana` with `admin-user` and `admin-password` for the initial
  local administrator. Provision these through the deployment's secret manager.
  Never put secret values in this tree. Grafana stores subsequent account
  changes in its database.
- The additional four ReadWriteOnce claims request 16 GiB in total.
  Supply a default storage class or configure the claims explicitly. The
  exporter uses an amd64 node and the existing Redis broker in database 2.
  Update the APIs, workers, Beat and exporter together if the broker requires
  a different endpoint, credentials or TLS. The APIs keep their application
  `REDIS_URL` and use `CELERY_BROKER_URL` and `CELERY_RESULT_BACKEND` for Celery.
- Before upgrading existing workers, review any backlog in the `celery` queue.
  The analysis worker now consumes maintenance, calibration and retention
  tasks scheduled there. Check the retention dry-run setting before rollout.
- Use an ingress-policy-enforcing CNI. Only cluster-internal Services are
  installed. Grafana has no application ingress. Use authorized Kubernetes
  port forwarding, for example
  `kubectl -n spectra-lab port-forward svc/grafana 3000:3000`.
  Review any additional additive policies and outbound restrictions for
  DNS, the broker, pod scrapes, object storage and the webhook.
- Verify the backup images provide Bash and curl for PostgreSQL, and curl
  or compatible wget for MinIO. A failed metric push warns and leaves
  the old timestamp in place. A failed backup still fails its job. Neither
  failure should advance the reported time of the last successful copy.

## Qualification and recovery

The Process Runs dashboard shows worker events for execution tasks. A task
can return normally after recording a cancelled or failed run. Use the run
records for process outcomes. Counter-based task totals are estimates and
require multiple scrapes. A blank failure ratio indicates insufficient data
or no observed completions during the window.

After an authorized staging rollout verify target counts against ready pods,
dashboard queries, queue depth, real backup timestamps for both targets,
delivery and resolution at the intended receiver, and persistence after a
pod restart. Exercise a separate restore drill before relying on the backups.
The absence rule waits 36 hours. Test a new install directly instead of
assuming a quiet first day proves success. The monitoring processes are single
replicas. Use an independent external check for cluster-wide failures and
receiver outages. A local exercise cannot establish high availability,
image pullability, cluster DNS, CNI enforcement or the operator's delivery path.

To roll back, reconcile the prior unmonitored overlay to turn off pushes and
remove only the monitoring resources through the deployment controller.
Preserve PVCs and any required history. Do not delete the composed overlay as
a unit because it contains application resources too.
