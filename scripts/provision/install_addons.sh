#!/usr/bin/env bash
# Runbook step 2 — install the three cluster add-ons the manifests assume:
# ingress-nginx, cert-manager (+ Let's Encrypt ClusterIssuer), sealed-secrets.
#
# Prereq: kubectl pointed at the target cluster (runbook step 1).
# Usage:   ./scripts/provision/install_addons.sh you@example.com
# Idempotent — safe to re-run.
set -euo pipefail

ACME_EMAIL="${1:?usage: install_addons.sh <acme-email>}"

echo "==> Cluster: $(kubectl config current-context)"
kubectl get nodes >/dev/null # fail fast if kubectl isn't wired

echo "==> ingress-nginx"
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/cloud/deploy.yaml
kubectl wait --namespace ingress-nginx --for=condition=Available deployment/ingress-nginx-controller --timeout=5m

echo "==> cert-manager"
kubectl apply -f https://github.com/cert-manager/cert-manager/releases/latest/download/cert-manager.yaml
kubectl wait --namespace cert-manager --for=condition=Available deployment/cert-manager --timeout=5m
kubectl wait --namespace cert-manager --for=condition=Available deployment/cert-manager-webhook --timeout=5m

echo "==> Let's Encrypt ClusterIssuer (email: $ACME_EMAIL)"
# Retry: the webhook can reject the first apply right after it reports Available.
for i in 1 2 3 4 5; do
  if kubectl apply -f - <<EOF
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt
spec:
  acme:
    server: https://acme-v02.api.letsencrypt.org/directory
    email: ${ACME_EMAIL}
    privateKeySecretRef:
      name: letsencrypt-account-key
    solvers:
      - http01:
          ingress:
            class: nginx
EOF
  then break; else echo "   webhook not ready, retrying (${i}/5)…"; sleep 10; fi
done

echo "==> sealed-secrets controller"
kubectl apply -f https://github.com/bitnami-labs/sealed-secrets/releases/latest/download/controller.yaml
kubectl wait --namespace kube-system --for=condition=Available deployment/sealed-secrets-controller --timeout=5m

echo "==> namespace"
kubectl create namespace spectra-lab-production --dry-run=client -o yaml | kubectl apply -f -

echo
echo "✅ Add-ons installed. Ingress external IP (create your DNS A records to it):"
kubectl get svc -n ingress-nginx ingress-nginx-controller \
  -o jsonpath='{.status.loadBalancer.ingress[0].ip}{"\n"}' || \
  echo "   (LoadBalancer IP still provisioning — re-run: kubectl get svc -n ingress-nginx)"
