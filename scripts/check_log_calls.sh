#!/usr/bin/env bash
# scripts/check_log_calls.sh — Phase 5.1
#
# Flag f-string log calls. Structured logs lose their value when the
# message field is an opaque pre-formatted string — JSON consumers
# can't filter on user_id when user_id is mashed into the message.
#
# This script is informational today (Phase 5.1). Wired into CI
# blocking mode in Phase 8.1 alongside the rest of the lint config.
#
# Pattern flagged:
#     logger.info(f"...")
#     logger.warning(f"...")
#     logger.error(f"...")
#     logger.debug(f"...")
#     logger.exception(f"...")
#     log.info(f"...")  (and same for the structlog get_logger() result)
#
# Pattern preferred:
#     logger.info("event_name", user_id=str(user.id), ...)
#
# Exit codes:
#   0  no f-string log calls found
#   1  one or more found (informational; doesn't fail CI yet)

set -uo pipefail

# Match: <ident>.<info|warning|error|debug|exception|critical>(f"...")
PATTERN='\.(info|warning|error|debug|exception|critical)\(f["'"'"']'

# Files we EXCLUDE from the scan:
#   - tests/ — assertion strings often want f-strings
#   - the script itself
#   - vendored third-party code under .venv*/ etc.
violations=$(git grep -nE "$PATTERN" -- \
  ":!tests/**" \
  ":!**/tests/**" \
  ":!.venv*/**" \
  ":!scripts/check_log_calls.sh" \
  2>/dev/null || true)

if [ -n "$violations" ]; then
  count=$(echo "$violations" | wc -l | tr -d ' ')
  echo "ℹ️  Found $count f-string log call(s) (informational, not failing CI yet):"
  echo "$violations" | head -30 | sed 's/^/    /'
  if [ "$count" -gt 30 ]; then
    echo "    ... ($count - 30 more)"
  fi
  echo
  echo "Phase 5.1 prefers structured kwargs over f-string messages:"
  echo "    BAD:  logger.info(f\"User {user.id} did X\")"
  echo "    GOOD: logger.info(\"user.did_x\", user_id=str(user.id))"
  echo
  echo "This is informational today; Phase 8.1 will wire it as a blocking lint."
  # Don't exit 1 — keep informational until 8.1.
  exit 0
fi

echo "✅ scripts/check_log_calls.sh: no f-string log calls in service code"
exit 0
