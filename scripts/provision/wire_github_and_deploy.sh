#!/usr/bin/env bash
# Runbook step 5 — hand the cluster to GitHub Actions and fire the deploy.
# Sets the KUBE_CONFIG repo secret from the current kubectl context (via
# gh, which uses your existing GitHub auth) and pushes the release tag
# that triggers the full CD run: build → scan → push → release → deploy.
#
# Prereqs: steps 2+4 done; gh CLI authenticated; clean main checkout.
# Usage:   ./scripts/provision/wire_github_and_deploy.sh v0.1.1
set -euo pipefail

TAG="${1:?usage: wire_github_and_deploy.sh <tag, e.g. v0.1.1>}"
[[ "$TAG" == v* ]] || { echo "tag must start with v (CD triggers on v*)"; exit 1; }

echo "==> Cluster to be handed to CI: $(kubectl config current-context)"
read -r -p "    Set KUBE_CONFIG on the GitHub repo from this context? [y/N] " ok
[[ "$ok" == y* || "$ok" == Y* ]] || { echo "aborted"; exit 1; }

kubectl config view --raw --minify | base64 | gh secret set KUBE_CONFIG
echo "   KUBE_CONFIG set."

echo "==> tagging $TAG on current HEAD ($(git rev-parse --short HEAD))"
git tag -a "$TAG" -m "SPECTRA-Lab $TAG — cluster deploy"
git push origin "$TAG"

echo
echo "✅ CD firing. Watch it:  gh run watch \$(gh run list --workflow=cd.yml --limit 1 --json databaseId --jq '.[0].databaseId')"
echo "   When green:           kubectl get pods -n spectra-lab-production"
echo "   Then runbook step 6:  kubectl exec -n spectra-lab-production deploy/analysis-service -- \\"
echo "                           python bootstrap_admin.py --org \"Your Lab\" --email you@yourdomain.com"
