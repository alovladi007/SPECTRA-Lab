# Kubernetes secrets — Phase 4.4 pattern

This directory holds the encrypted-secret manifests SPECTRA-Lab uses in production.
We use [Sealed Secrets](https://sealed-secrets.netlify.app/) for the simplest
"secrets-in-git" pattern that's still safe — committed manifests are encrypted
with the cluster's controller key and decrypt only inside the target cluster.

For the full setup runbook see [`docs/deployment/SECRETS.md`](../../../docs/deployment/SECRETS.md).

## Files in this directory

| File | What it does |
|---|---|
| `database-credentials-template.yaml` | Template for the postgres credentials Secret. Copy + fill via `kubeseal`. |
| `jwt-secret-template.yaml` | Template for the JWT signing secret. |
| `oidc-credentials-template.yaml` | Template for the Keycloak / OIDC client secret (Phase 4.1). |
| `minio-credentials-template.yaml` | Template for MinIO root user/password. |
| `grafana-admin-template.yaml` | Template for the Grafana admin password. |

The real `*-sealed.yaml` files (encrypted, safe to commit) get added to the
overlay's `kustomization.yaml` and never to the base. Templates here are the
starting point; the encrypted versions live alongside them in the
production overlay.

## Why Sealed Secrets and not External Secrets Operator

Both work. Sealed Secrets:
- Single CRD, simple controller, no external dependencies.
- Self-contained: secrets decrypt where the controller runs (the
  cluster), no external secret store needed.
- Trade-off: rotating a secret means re-encrypting and re-applying.

External Secrets Operator:
- Pulls from AWS Secrets Manager / GCP Secret Manager / Vault / etc.
- Better for orgs that already run a centralized secret store.
- Trade-off: extra moving piece (the secret store).

We picked Sealed Secrets because the team isn't running a centralized
secret store yet. Switching later is straightforward — the Secret
objects in K8s look identical to consumers either way.

## Quick start

```bash
# One-time: install the controller in your cluster.
kubectl apply -f https://github.com/bitnami-labs/sealed-secrets/releases/download/v0.27.1/controller.yaml

# Encrypt a secret. The kubeseal CLI talks to the controller in-cluster.
echo -n "my-real-secret" | kubectl create secret generic jwt-secret \
  --from-file=secret-key=/dev/stdin --dry-run=client -o yaml \
  | kubeseal --format yaml > k8s/overlays/production/jwt-secret-sealed.yaml

# Apply the encrypted manifest. The controller decrypts inside the cluster
# and creates the corresponding Secret object.
kubectl apply -f k8s/overlays/production/jwt-secret-sealed.yaml
```
