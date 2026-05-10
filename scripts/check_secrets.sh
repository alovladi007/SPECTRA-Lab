#!/usr/bin/env bash
# scripts/check_secrets.sh — Phase 4.4
#
# Fail the build if any non-test, non-doc file contains a known-bad
# secret literal. Used as a CI gate and the basis for a pre-commit
# hook.
#
# This is a defense-in-depth pass alongside gitleaks (.pre-commit-config.yaml).
# Gitleaks is broader; this script targets the specific known-bad
# strings that have appeared in this codebase historically.
#
# Exit codes:
#   0  no matches
#   1  one or more known-bad strings found in code/config

set -uo pipefail

# Strings we explicitly forbid in code / compose / k8s manifests.
# Append to this list when a new placeholder is identified.
KNOWN_BAD=(
  "dev-secret-change-in-production"
  "spectra123"
  "spectra-grafana-local-dev-password-change-me"
  "spectra-local-dev-password-change-me"
  "spectra-minio-local-dev-password-change-me"
  "local-dev-jwt-secret-replace-with-openssl-rand-base64-48"
)

# Files where these strings ARE allowed (env templates, audit docs,
# the build plan, and this script itself).
EXCLUDE_FILES=(
  ".env.example"
  "scripts/check_secrets.sh"
  "docs/BUILD_PLAN.md"
  "docs/architecture/SCHEMA_AUDIT.md"
  "docs/architecture/MULTITENANCY.md"
  "docs/deployment/SECRETS.md"
  "services/shared/config.py"
)

# Build the grep exclusion args.
EXCLUDE_ARGS=()
for f in "${EXCLUDE_FILES[@]}"; do
  EXCLUDE_ARGS+=(":!$f")
done

violations=0

for needle in "${KNOWN_BAD[@]}"; do
  matches=$(git grep -n -- "$needle" -- "${EXCLUDE_ARGS[@]}" 2>/dev/null || true)
  if [ -n "$matches" ]; then
    echo "❌ Forbidden secret literal '$needle' found in:"
    echo "$matches" | sed 's/^/    /'
    violations=$((violations + 1))
  fi
done

if [ "$violations" -gt 0 ]; then
  echo
  echo "Found $violations forbidden secret literal(s) in committed files."
  echo "Move secrets to .env (gitignored) or your secrets manager."
  echo "See docs/deployment/SECRETS.md."
  exit 1
fi

echo "✅ scripts/check_secrets.sh: no forbidden secrets in committed files"
exit 0
