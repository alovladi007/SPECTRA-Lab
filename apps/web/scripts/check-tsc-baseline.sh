#!/usr/bin/env bash
#
# Frontend type-error RATCHET gate.
#
# The apps/web codebase carries a large number of pre-existing TypeScript errors
# (mostly UI-primitive prop typing). Fixing them all at once is out of scope, but
# we must stop NEW ones from creeping in. This script runs `tsc --noEmit`, counts
# the errors, and compares the count to the committed baseline in tsc-baseline.txt:
#
#   count >  baseline  -> FAIL  (you introduced type errors — fix them, or they're
#                                listed below so you can see exactly which)
#   count <  baseline  -> PASS, but loudly asks you to LOWER the baseline so the
#                                ratchet tightens and the win is locked in
#   count == baseline  -> PASS
#
# Determinism: the TypeScript version is pinned by apps/web/package-lock.json
# (npm ci installs it), and tsconfig.tsbuildinfo is gitignored, so CI computes
# the same count as a clean local run.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 2  # -> apps/web

BASELINE_FILE="tsc-baseline.txt"
if [[ ! -f "$BASELINE_FILE" ]]; then
  echo "::error::$BASELINE_FILE not found"
  exit 2
fi
baseline=$(cat "$BASELINE_FILE")
if [[ ! "$baseline" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "::error::Invalid TypeScript error baseline."
  exit 2
fi

# Force a full (non-incremental) check so the count can't be poisoned by a stale
# cache on a developer machine.
rm -f tsconfig.tsbuildinfo

echo "Running tsc --noEmit (baseline: ${baseline}) ..."
out=$(npx --no-install tsc --noEmit --pretty false 2>&1)
status=$?
count=$(printf '%s\n' "$out" | grep -cE 'error TS' || true)

# TypeScript returns 1 or 2 for completed runs with compiler diagnostics.
# An unavailable compiler, an OOM kill, or a crash can also leave partial output.
if (( status > 2 || (status != 0 && count == 0) || (status == 0 && count != 0) )); then
  echo "::error::TypeScript check did not finish reliably (exit $status, $count diagnostics)."
  printf '%s\n' "$out" | tail -n 20
  exit 2
fi

echo "tsc error count: ${count} (baseline: ${baseline})"

if [[ "$count" -gt "$baseline" ]]; then
  echo "::error::Frontend TypeScript errors INCREASED ${baseline} -> ${count} (+$((count - baseline)))."
  echo "New/changed type errors (full list):"
  printf '%s\n' "$out" | grep -E 'error TS' || true
  echo ""
  echo "Fix the new errors, or — only if they are genuinely pre-existing and you"
  echo "understand why the count rose — update apps/web/${BASELINE_FILE}."
  exit 1
fi

if [[ "$count" -lt "$baseline" ]]; then
  echo "::warning::Nice — TypeScript errors DECREASED ${baseline} -> ${count} (-$((baseline - count)))."
  echo "Lock the win in by lowering the baseline:  echo ${count} > apps/web/${BASELINE_FILE}"
  # Do not fail on improvement; just nudge.
fi

echo "✅ Frontend typecheck within baseline."
