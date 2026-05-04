# SPECTRA-Lab — Native dev environment dependencies
#
# This Brewfile captures the macOS Homebrew packages needed to run the
# platform WITHOUT Docker. Docker remains the primary path (see the
# main Makefile and `make smoke-test-build`); this is the documented
# fallback for when Docker is broken or you want faster inner-loop
# iteration on a single service.
#
# Add to your shell once:
#   brew bundle install
#
# Then bring up native services with:
#   make dev-native-up
#
# See docs/dev-native.md for the full when/how-to-switch story.
#
# Authored in Session 1.6 of docs/BUILD_PLAN.md.

# ----------------------------------------------------------------------------
# Native datastores (Docker fallback)
# ----------------------------------------------------------------------------
# Postgres on the Homebrew default port 5432; Docker uses 5435 to avoid
# colliding with this if both are installed.
brew "postgresql@15"

# Redis on the Homebrew default port 6379; Docker uses 6381.
brew "redis"

# ----------------------------------------------------------------------------
# Language runtimes
# ----------------------------------------------------------------------------
# Python 3.11 — the version pinned by every service's Dockerfile and CI.
# Without this, the system Python (3.9 on current macOS) gets used and
# trips on syntax that the codebase relies on.
brew "python@3.11"

# Node 20 — the version `apps/web/package.json` declares.
brew "node@20"

# ----------------------------------------------------------------------------
# Python tooling
# ----------------------------------------------------------------------------
# uv — fast deterministic pip+venv replacement (Astral). 10-100× faster
# than pip and reproducibly resolves transitive deps. Used by all
# `make venv-*` and `make serve-*` targets.
brew "uv"

# ----------------------------------------------------------------------------
# Optional: alternative Docker runtime
# ----------------------------------------------------------------------------
# colima — lightweight Docker daemon for macOS. Drop-in replacement for
# Docker Desktop without the GUI bloat or daemon-stuck-on-disk-pressure
# bugs. If you keep Docker as your primary path, this is the recommended
# host. See docs/dev-native.md for the switch.
brew "colima"

# Docker CLI + compose plugin — needed regardless of which daemon
# (Docker Desktop OR colima) is providing the runtime.
brew "docker"
brew "docker-compose"
