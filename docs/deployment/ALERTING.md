# Alerting runbook

**Status:** Authored Session 5.3.

The observability stack has three layers:

1. **Prometheus** scrapes `/metrics` from each service every 15s.
   Alerting rules live in `infra/prometheus/alerts.yml` and are
   evaluated continuously.
2. **Alertmanager** receives firing alerts, deduplicates them, and
   forwards to one or more receivers (webhook, Slack, PagerDuty,
   email).
3. **Grafana** reads Prometheus for dashboard rendering. The
   five dashboards in `infra/grafana/dashboards/` are provisioned
   automatically at Grafana startup.

## Alerts shipped in 5.3

| Alert | Severity | Trigger | For |
|---|---|---|---|
| `ServiceDown` | critical | `up{job=~"spectra-.*"} == 0` | 2m |
| `HighErrorRate` | warning | `5xx rate > 5%` | 5m |
| `HighRequestLatency` | warning | `p95 latency > 2s` | 10m |
| `CeleryQueueBackedUp` | warning | `queue depth > 100` | 10m |
| `CeleryHighFailureRate` | warning | `failure rate > 10%` | 10m |
| `DatabasePoolNearExhaustion` | warning | `pool saturation > 80%` | 5m |
| `SPCAlertSpike` | warning | `current rate > 1.5× daily avg` | 10m |

Each alert's `for:` window is the soak time before it fires —
prevents flapping alerts on transient spikes.

## Local dev: end-to-end test

```bash
# 1. Bring up the stack with metrics + alerts wired.
COMPOSE_PROFILES=auth docker compose up -d

# 2. Verify Prometheus sees all targets as UP.
open http://localhost:9090/targets
#   Should show: spectra-analysis, spectra-lims, spectra-process_control,
#   spectra-celery-exporter, prometheus — all "UP".

# 3. Verify Grafana loads the dashboards.
open http://localhost:3001
#   Login: admin / $GF_SECURITY_ADMIN_PASSWORD
#   Sidebar > Dashboards > SPECTRA-Lab folder
#   Five dashboards: Platform Overview, Process Runs, SPC Alerts,
#   Celery, Database.

# 4. Verify Alertmanager is wired.
open http://localhost:9093
#   Should show the configured receiver and any firing alerts.

# 5. Trigger an alert manually.
docker compose stop analysis
# Wait ~3 minutes (2m soak time + scrape interval slack).
# ServiceDown should fire and appear in Alertmanager.
```

## Production wiring

The default `webhook-default` receiver in `infra/alertmanager/alertmanager.yml`
sends to httpbin (a no-op). To wire real channels:

### Slack

```yaml
receivers:
  - name: slack-platform
    slack_configs:
      - api_url: 'https://hooks.slack.com/services/REDACTED/REDACTED/REDACTED'
        channel: '#spectra-alerts'
        send_resolved: true
        title: '{{ .GroupLabels.alertname }}'
        text: '{{ range .Alerts }}{{ .Annotations.description }}{{ end }}'
```

The Slack webhook URL is a secret — store it via Sealed Secrets
(see `docs/deployment/SECRETS.md`) and inject it into Alertmanager's
config via a config-map mount in the production overlay.

### PagerDuty

```yaml
receivers:
  - name: pagerduty-critical
    pagerduty_configs:
      - service_key: 'REDACTED-PAGERDUTY-INTEGRATION-KEY'
        send_resolved: true
        severity: '{{ .GroupLabels.severity }}'
        description: '{{ .GroupLabels.alertname }}: {{ .Annotations.summary }}'
```

Route critical alerts to PagerDuty with a tighter `repeat_interval`:

```yaml
route:
  routes:
    - match: {severity: critical}
      receiver: pagerduty-critical
      repeat_interval: 5m
      continue: true
    - receiver: slack-platform   # everything else goes to Slack
```

### Email (SMTP)

```yaml
global:
  smtp_smarthost: 'smtp.example.com:587'
  smtp_from: 'alerts@example.com'
  smtp_auth_username: 'alerts@example.com'
  smtp_auth_password: 'REDACTED'
  smtp_require_tls: true

receivers:
  - name: email-oncall
    email_configs:
      - to: 'oncall@example.com'
        send_resolved: true
```

## Silencing alerts

Use Alertmanager's UI (http://localhost:9093/#/silences) or the API to
silence alerts during planned maintenance:

```bash
amtool silence add \
  alertname=CeleryQueueBackedUp \
  --duration=2h \
  --comment="Bulk reprocessing in progress"
```

## Runbook discipline

Each alert annotation (`summary`, `description`) should answer:

1. **What is this?** A short title (already in `summary`).
2. **What's the user-facing impact?** (in `description`).
3. **What's the first thing to check?** (in `description`).

Phase 5.3's alerts cover (1) and partially (2). Phase 9 (production
deployment) should add full per-alert runbook URLs in the annotations:

```yaml
annotations:
  summary: "..."
  description: "..."
  runbook_url: "https://wiki.example.com/runbooks/celery-queue-backed-up"
```

## Tunables

If the defaults are too noisy or too quiet:

| Parameter | File | Effect |
|---|---|---|
| `for:` on each rule | `infra/prometheus/alerts.yml` | Soak time before firing |
| `repeat_interval` | `infra/alertmanager/alertmanager.yml` | How often to re-fire while still active |
| `group_wait` / `group_interval` | `infra/alertmanager/alertmanager.yml` | Initial dedup window / cadence |
| Alert thresholds (e.g. `> 0.05`, `> 100`) | `infra/prometheus/alerts.yml` | The trigger level itself |

## What 5.3 didn't do

- Per-alert runbook URLs (mentioned above; lands in Phase 9 alongside
  production deployment).
- Alert correlation / deduplication beyond Alertmanager's defaults.
- SLO-based alerting (burn-rate windows). Worth adding if/when SLOs are
  defined.
- Multi-environment routing (dev alerts vs prod alerts to different
  channels). Single `webhook-default` for now; production overlay will
  supply its own `alertmanager.yml`.
