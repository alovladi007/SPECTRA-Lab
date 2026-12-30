# Production go-live runbook

**Status:** Authored after the v0.1.0 CD proof. This is the exact sequence
from "nothing provisioned" to "logged into the platform at your domain."

Everything code-side is done and proven: the four service images build,
scan clean (zero HIGH/CRITICAL), and push to ghcr on every `v*` tag; the
manifests render in CI and deploy every workload (services, workers,
MinIO, Postgres, redis, backups); migrations run automatically via the
analysis init container; `bootstrap_admin.py` creates the first admin.
What remains is provisioning — accounts, a domain, and secret values —
which no pipeline can do for you.

Related docs: [SECRETS.md](SECRETS.md) (Sealed Secrets flow),
[AUTH.md](AUTH.md) (SSO vs built-in auth), [MIGRATIONS.md](MIGRATIONS.md),
[ALERTING.md](ALERTING.md).

---

## 0. Decisions to make first

| Decision | Default recommendation |
|---|---|
| Cloud | Any managed Kubernetes. DigitalOcean is the cheapest/simplest; EKS/GKE if you have org reasons. |
| Database | Start with the in-cluster Postgres StatefulSet (it ships with tuned config + pg_dump CronJob). Move to managed Postgres before real customer data. |
| Object storage | Start with in-cluster MinIO (ships in `k8s/base/minio.yaml`). Swap `OBJECT_STORE_ENDPOINT` to managed S3 later — the app speaks plain S3 either way. |
| SSO | Skip at first (`OIDC_ENABLED=false`, built-in auth). Add Keycloak later per AUTH.md. |
| Domain | You need one you control, plus the ability to add DNS records. |
| Email (SMTP) | Optional at first: without an `smtp-credentials` secret, reset/invite emails are logged by the lims pod instead of sent. Any relay works (SES, Mailgun, your org's). See `k8s/base/secrets/smtp-credentials-template.yaml`. |

Rough monthly cost at the small end (DO): 3-node cluster (~$72) +
load balancer (~$12) + volumes (~$5) ≈ **$90/month**.

## 1. Create the cluster

Pick one:

```bash
# DigitalOcean (doctl auth init first)
doctl kubernetes cluster create spectra-lab \
  --region nyc1 --version latest \
  --node-pool "name=default;size=s-4vcpu-8gb;count=3"

# AWS (eksctl)
eksctl create cluster --name spectra-lab --region us-east-1 \
  --nodes 3 --node-type t3.large

# GCP
gcloud container clusters create spectra-lab \
  --zone us-east1-b --num-nodes 3 --machine-type e2-standard-4
```

All three leave `kubectl` pointed at the new cluster. Verify:

```bash
kubectl get nodes
```

## 2. Install cluster add-ons

One command (installs all three controllers, the ClusterIssuer, and the
namespace, then prints the ingress IP for step 3):

```bash
./scripts/provision/install_addons.sh you@yourdomain.com
```

What it does, if you prefer it by hand:

```bash
# NGINX ingress controller (the Ingress uses nginx.ingress.* annotations)
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/cloud/deploy.yaml

# cert-manager (issues the spectra-lab-tls certificate)
kubectl apply -f https://github.com/cert-manager/cert-manager/releases/latest/download/cert-manager.yaml

# Sealed Secrets controller (per SECRETS.md)
kubectl apply -f https://github.com/bitnami-labs/sealed-secrets/releases/latest/download/controller.yaml
```

Then create a ClusterIssuer for Let's Encrypt (one-time):

```bash
kubectl apply -f - <<'EOF'
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt
spec:
  acme:
    server: https://acme-v02.api.letsencrypt.org/directory
    email: alovladi@gmail.com
    privateKeySecretRef:
      name: letsencrypt-account-key
    solvers:
      - http01:
          ingress:
            class: nginx
EOF
```

## 3. DNS

Get the ingress controller's external IP:

```bash
kubectl get svc -n ingress-nginx ingress-nginx-controller -o jsonpath='{.status.loadBalancer.ingress[0].ip}'
```

Create two **A records** at your DNS provider pointing at that IP:
your app host (e.g. `lab.yourdomain.com`) and API host
(e.g. `api.lab.yourdomain.com`).

## 4. Set your real hostnames

`k8s/base/ingress.yaml` ships `spectra-lab.example.com` placeholders.
Patch them in the production overlay (edit
`k8s/overlays/production/production-patches.yaml`, or sed the base once
you've forked your infra): replace both `host:` values with your real
hosts, and add the cert-manager annotation so TLS is issued
automatically:

```yaml
metadata:
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt
```

Commit this to the repo — hostnames are not secrets, and the CD deploy
applies from the repo.

## 5. Provision secrets

Application secrets are one command (generates strong values, seals them
against this cluster, writes committable manifests + kustomization under
`k8s/overlays/production/sealed/`):

```bash
./scripts/provision/make_sealed_secrets.sh
```

This is an initial setup command. Verify the cluster context and the
`spectra-lab-production` namespace before running it. Running it again
generates different values. Coordinate role password changes with the database
owner before changing any installed Secret. The migration creates the
application role only when it is absent.

Production needs a storage class named `fast-ssd` or a reviewed change to the
claim template. The Alpine PostgreSQL image uses UID and GID 70. Review the
owner of an existing data volume before upgrading, especially a deployment
previously configured for UID 999. Do not change a database volume while the
server is running. The PostgreSQL ingress policy requires a CNI that enforces
NetworkPolicy. Reconcile any external clients and policies separately.

The registry pull secret, backup identities, storage configuration and any
optional monitoring secrets require environment-specific values.

The namespace must exist first:

```bash
kubectl apply -k k8s/overlays/production --dry-run=client >/dev/null 2>&1 || true
kubectl create namespace spectra-lab-production --dry-run=client -o yaml | kubectl apply -f -
```

**a. Registry pull secret** (the ghcr images are private). Create a
GitHub fine-grained PAT with only `read:packages`, then:

```bash
kubectl create secret docker-registry ghcr-pull-secret \
  --namespace spectra-lab-production \
  --docker-server=ghcr.io \
  --docker-username=alovladi007 \
  --docker-password=<PAT> \
  --docker-email=unused@example.com
```

**b. Application secrets.** Generate real values
(`openssl rand -base64 48` for each password/key) and follow the Sealed
Secrets per-secret flow in [SECRETS.md](SECRETS.md) for:

| Secret | Keys |
|---|---|
| `jwt-secret` | `secret-key` |
| `postgres-credentials` | `username`, `password` |
| `migration-credentials` | `postgres-url` for the owner, using `postgresql+psycopg`. Only the migration init container reads it. |
| `database-credentials` | `postgres-url` for `spectra_app`, using `postgresql+psycopg`. Applications and workers use this restricted role. |
| `spectra-app-db` | `password` matching the application URI. The initial migration reads it. |
| `postgres-backup-credentials` | `postgres-url` for the dedicated read-only backup role. Use a libpq `postgresql://` URI. |
| `backup-credentials` | `aws-access-key-id`, `aws-secret-access-key` scoped to the backup destination |
| `minio-source-credentials`, `minio-dest-credentials` | Each requires `access-key` and `secret-key` for its own endpoint |
| `redis-credentials` | `redis-url` (`redis://redis:6379/0`) |
| `minio-credentials` | `root-user`, `root-password` |

The generated application secrets use the in-namespace database
`postgres:5432/spectra_lab`. The production overlay references the generated
sealed resources directly. Never commit the plaintext templates after filling
in real values. Staging uses separate placeholders in `spectra-lab`.

Provision backup identities separately through the cluster secret manager.
The backup role must read all in-scope tenant records and sequences for a
complete dump. Have the database owner verify it with an isolated restore
drill. Do not use the application or migration role to run backups.
Replace all placeholder bucket and endpoint settings before scheduling
the jobs. The MinIO mirror removes destination objects deleted at the source.
Read the [recovery guide](../operations/BACKUP_RESTORE.md) first.

The default CD workflow selects the ordinary production overlay. For optional
monitoring, reconcile the [monitored overlay](../../k8s/monitoring/README.md)
through your deployment controller and provide its two additional secrets.
Do not manage both versions of the same namespace concurrently.

## 6. Wire GitHub to the cluster

```bash
# Export a kubeconfig scoped to the cluster and base64 it
kubectl config view --raw --minify | base64 | pbcopy

# Then: GitHub repo → Settings → Secrets and variables → Actions →
#   New repository secret → name KUBE_CONFIG, paste the value.
```

This single secret flips the CD `Deploy` job from its no-op notice to a
live `kubectl apply -k` + tagged-image rollout.

## 7. Deploy

Steps 6+7 in one command (sets KUBE_CONFIG from your current kubectl
context via gh, tags, and pushes):

```bash
./scripts/provision/wire_github_and_deploy.sh v0.1.1
```

Or by hand:

```bash
git tag -a v0.1.1 -m "first cluster deploy" && git push origin v0.1.1
```

Watch the run: build → scan → push → release → **Deploy** (now live).
The analysis init container runs `alembic upgrade head` before anything
serves traffic. Verify from your machine:

```bash
kubectl get pods -n spectra-lab-production   # everything Running/Completed
```

Expected workloads: analysis-service, lims-service,
process-control-service, frontend-service, celery-worker, celery-beat,
pc-worker, redis, postgres, minio, plus completed minio-init and backup
CronJobs scheduled.

## 8. First admin

```bash
kubectl exec -n spectra-lab-production deploy/analysis-service -- \
  python bootstrap_admin.py --org "Your Lab" --email you@yourdomain.com
```

The generated password prints **once**. It refuses to run if the org
already has an admin (exit 2), and `seed_demo` refuses production — this
is the only first-user path.

## 9. Verify

- `https://<your-app-host>/login` → log in with the bootstrap admin.
- Create a sample in LIMS, run an ellipsometry analyze, check the
  equipment page — the same three paths the CI smoke test proves.
- `kubectl logs -n spectra-lab-production deploy/celery-worker` shows the worker
  consuming queues.

## 10. Day 2

- **Backups**: pg_dump + MinIO-mirror CronJobs ship in
  `k8s/base/backup/` — verify the first nightly run, then practice a
  restore per MIGRATIONS.md.
- **Alerting**: point Alertmanager at a real receiver per ALERTING.md.
- **Scaling**: bump `replicas` on lims/process-control/frontend or add
  nodes; celery-worker scales horizontally by replica count.
- **Hardening upgrades when ready**: managed Postgres, managed S3
  (swap `OBJECT_STORE_ENDPOINT` + `minio-credentials`), Keycloak SSO
  (AUTH.md), pinned MinIO image digest.
