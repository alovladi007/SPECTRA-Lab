# Secrets management

**Status:** Authored Session 4.4. Authoritative for both local dev and production.

SPECTRA-Lab handles secrets in three places:

1. **Local dev:** `.env` (gitignored) populated from `.env.example`.
2. **CI:** GitHub Actions secrets, injected as env vars to test jobs.
3. **Production / staging (Kubernetes):** [Sealed Secrets](https://sealed-secrets.netlify.app/), encrypted manifests committed under `k8s/overlays/<env>/`.

Rule of thumb: **no real secret value lives in a tracked file.** The pre-commit hook and CI's `secrets-guardrail` job enforce this — committing a known-bad placeholder fails the build.

## Required secrets

| Env var | What it is | Where it's set |
|---|---|---|
| `POSTGRES_PASSWORD` | Postgres password | `.env` (dev), Sealed Secret in `database-credentials` (prod) |
| `JWT_SECRET` | JWT signing key (also SessionMiddleware cookie key) | `.env` (dev), `jwt-secret/secret-key` (prod) |
| `MINIO_ROOT_PASSWORD` | MinIO root password | `.env` (dev), Sealed Secret (prod) |
| `GF_SECURITY_ADMIN_PASSWORD` | Grafana admin password | `.env` (dev), Sealed Secret (prod) |
| `OIDC_CLIENT_SECRET` | Keycloak client secret (only when `OIDC_ENABLED=true`) | `.env` (dev), `oidc-credentials/client-secret` (prod) |

Generate real values:

```bash
# Cryptographically random 32+ bytes for JWT and similar
openssl rand -base64 48

# OIDC client_secret comes from the Keycloak admin console.
```

## Local dev

```bash
cp .env.example .env
$EDITOR .env  # replace every "PLACEHOLDER" / "change-me" value
make dev-up
```

`.env` is in `.gitignore`. The pre-commit hook scans diffs; if you accidentally
paste a real secret into a tracked file, the hook blocks the commit.

If you want to bypass a single hook run (intentional staging of an example value):

```bash
SKIP=gitleaks,check-secrets-known-bad git commit -m "..."
```

## Pre-commit hook setup (one-time)

```bash
pip install pre-commit
pre-commit install
```

After install, every `git commit` runs:

- `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-merge-conflict`, `detect-private-key` (general hygiene)
- `gitleaks` (broad secret scanner)
- `check-secrets-known-bad` (project-specific: scans for the literal placeholder strings that have appeared historically)

CI runs the same set via `pre-commit run --all-files` (Phase 8.1).

## Production (Kubernetes + Sealed Secrets)

### One-time cluster setup

```bash
# Install the Sealed Secrets controller in the cluster.
kubectl apply -f https://github.com/bitnami-labs/sealed-secrets/releases/download/v0.27.1/controller.yaml

# Install the kubeseal CLI on your laptop.
brew install kubeseal   # macOS
# or: download from the same GitHub releases page
```

### Per-secret flow

For each secret, the round trip is:

1. Start from the template in `k8s/base/secrets/<name>-template.yaml`.
2. Replace the placeholder with the real value.
3. Run `kubeseal` to encrypt it. The encrypted output is safe to commit.
4. Place the sealed manifest under `k8s/overlays/<env>/`.
5. Add it to that overlay's `kustomization.yaml`.
6. Apply the overlay.

Example for `JWT_SECRET`:

```bash
# Generate the real value
JWT=$(openssl rand -base64 48)

# Build a Secret manifest in-memory and pipe through kubeseal
kubectl create secret generic jwt-secret \
  --namespace spectra-lab \
  --from-literal=secret-key="$JWT" \
  --dry-run=client -o yaml \
  | kubeseal --format yaml \
  > k8s/overlays/production/jwt-secret-sealed.yaml

# Verify the file is encrypted (no plaintext "secret-key" value visible)
grep secret-key k8s/overlays/production/jwt-secret-sealed.yaml

# Commit and apply via your normal kustomize flow
git add k8s/overlays/production/jwt-secret-sealed.yaml
git commit -m "feat: rotate JWT secret 2026-Q2"
kubectl apply -k k8s/overlays/production
```

### Rotation

Rotate any secret by repeating the generate → kubeseal → commit → apply flow.

For JWT specifically: tokens issued under the old secret stay valid for their
remaining TTL (15 min by default — see `ACCESS_TOKEN_EXPIRE_MINUTES`). To force
immediate invalidation, deploy with the new key and bump the
`ACCESS_TOKEN_EXPIRE_MINUTES` reset window or invalidate the refresh-token
table directly. Phase 4.4 does NOT implement automatic rotation.

For database passwords: alter the password in Postgres, then update the
Sealed Secret. There's a brief window during rollout where pods using the
old password will reconnect-fail; the rolling-update strategy handles this
correctly because new pods come up healthy with the new credentials before
old pods are terminated.

## CI guardrails

Two CI gates protect against secret drift:

1. **`secrets-guardrail`** — runs `scripts/check_secrets.sh` against the full
   tree on every push. Fails if any of the historically-known-bad placeholder
   strings appear outside the allowed exclusion list (`.env.example`, the
   audit docs, the script itself, and `services/shared/config.py`).

2. **`gitleaks`** (will be added when Session 8.1 rebuilds the lint config) —
   broader pattern-based scanner, catches AWS keys, Stripe keys, etc.

If CI fails on `secrets-guardrail`, the fix is to remove the literal and
regenerate via the env-var / Sealed Secret flow. If you genuinely need to add
a new placeholder string, update the `EXCLUDE_FILES` list in
`scripts/check_secrets.sh` AND document why in this file.

## What 4.4 did NOT do

These are deferred to a future hardening pass:

- **Automatic secret rotation.** Pods don't reload secrets without a restart;
  there's no Reloader-style operator wired up. Manual `kubectl rollout restart`
  after a rotation works for now.
- **Vault integration.** Sealed Secrets is the simpler choice; switching to
  External Secrets Operator + Vault is a one-day migration when there's a
  reason to.
- **`kubeseal` CLI in CI.** Currently only the `secrets-guardrail` runs;
  there's no automated re-seal-on-key-rotation. Operators do that manually.
- **Application-side env-var validation beyond `services/shared/config.py`.**
  Today, only secrets routed through `require_secret(...)` get the
  fail-loud-in-production check. Other env vars (DATABASE_URL, OIDC_*) follow
  conventional `os.getenv(...)` and rely on the application crashing on a bad
  value rather than refusing to start. Comprehensive env-var schema validation
  could be added with `pydantic-settings` in a future cleanup.
