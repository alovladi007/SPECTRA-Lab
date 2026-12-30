# SPECTRA-Lab Platform — Developer Makefile
#
# Rewritten in Session 1.4 of docs/BUILD_PLAN.md. The previous Makefile had
# 151 lines of Unicode smart-quote contamination that prevented `make` from
# parsing 35 of its 46 targets. Dead targets that referenced non-existent
# paths (infra/docker/docker-compose.yml, packages/common/, helm charts,
# scripts/dev/) were removed entirely. Targets in this file are the ones
# that actually work or are expected to work after Phases 2 and 3 of the
# build plan.
#
# Targets that will return as the build plan progresses:
#   - lint, format, typecheck (Session 8.1)
#   - test-coverage with the new 80% gate (Session 8.1)
#   - build (Docker image build) (Session 8.3)
#   - deploy-staging, deploy-prod (Sessions 9.2, 9.3)

.DEFAULT_GOAL := help

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

# Canonical local-dev DATABASE_URL. Override via environment if needed.
# Docker stack uses 5435 (avoids colliding with Homebrew Postgres on 5432).
DB_URL ?= postgresql+psycopg://spectra:spectra@localhost:5435/spectra

# Native (non-Docker) DATABASE_URL — Homebrew Postgres on its default port.
# Used by the dev-native-* and serve-* targets. See docs/dev-native.md.
DB_URL_NATIVE ?= postgresql+psycopg://spectra:spectra@localhost:5432/spectra

# Repo-root docker-compose file (the only compose file).
COMPOSE := docker compose -f docker-compose.yml

# Per-service venv directories used by venv-* and serve-* native targets.
# Each service has its own because requirements pin different starlette /
# httpx versions and can't share a single venv.
VENV_ANALYSIS := .venv-analysis
VENV_LIMS := .venv-lims
VENV_PROCESS_CONTROL := .venv-process_control

# Colors (ASCII escapes; safe in Make).
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[0;33m
RED := \033[0;31m
NC := \033[0m

# ----------------------------------------------------------------------------
# Help
# ----------------------------------------------------------------------------

.PHONY: help
help: ## Show this help message
	@printf "$(BLUE)SPECTRA-Lab Platform — Developer Commands$(NC)\n\n"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-22s$(NC) %s\n", $$1, $$2}'
	@printf "\nCanonical DATABASE_URLs:\n"
	@printf "  Docker stack:  $(DB_URL)\n"
	@printf "  Native (brew): $(DB_URL_NATIVE)\n"
	@printf "Override with: DATABASE_URL=... make <target>\n"
	@printf "Native dev path (Docker fallback): see docs/dev-native.md\n"

# ----------------------------------------------------------------------------
# Development environment (Docker)
# ----------------------------------------------------------------------------

.PHONY: dev-up dev-down dev-logs dev-status
dev-up: ## Start all services (db, redis, analysis, lims, web, etc.) via docker compose
	@printf "$(BLUE)Starting SPECTRA-Lab development stack...$(NC)\n"
	@# alembic/ is BAKED into the migrate image (see docker-compose.yml), so a
	@# migration applied from the host leaves the image behind and `alembic
	@# upgrade head` fails with "Can't locate revision ...". The migrate service
	@# gates analysis, lims, process_control, pc-worker and web via
	@# service_completed_successfully, so that one failure means five services
	@# never start. Rebuilding first is cached and cheap when nothing changed.
	@printf "$(BLUE)Ensuring the migrate image matches alembic/...$(NC)\n"
	$(COMPOSE) build migrate
	$(COMPOSE) up -d
	@printf "$(GREEN)Stack started. See TROUBLESHOOTING.md for service URLs.$(NC)\n"

dev-down: ## Stop all services without removing volumes
	@printf "$(YELLOW)Stopping SPECTRA-Lab development stack...$(NC)\n"
	$(COMPOSE) down

dev-logs: ## Tail logs from all services (Ctrl-C to stop)
	$(COMPOSE) logs -f

dev-status: ## Show status of all containers
	$(COMPOSE) ps

# ----------------------------------------------------------------------------
# Database (Postgres on host port 5435)
# ----------------------------------------------------------------------------

.PHONY: db-up db-down db-status db-shell db-reset
db-up: ## Start Postgres container only
	@printf "$(BLUE)Starting Postgres...$(NC)\n"
	$(COMPOSE) up -d db
	@sleep 2
	@docker exec spectra-db pg_isready -U spectra && \
		printf "$(GREEN)Database ready$(NC)\n" || \
		printf "$(YELLOW)Database starting...$(NC)\n"

db-down: ## Stop Postgres container (volumes preserved)
	@printf "$(YELLOW)Stopping Postgres...$(NC)\n"
	$(COMPOSE) stop db

db-status: ## Show Postgres container status
	@docker ps --filter name=spectra-db --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
	@docker exec spectra-db pg_isready -U spectra 2>/dev/null && \
		printf "$(GREEN)Postgres is accepting connections$(NC)\n" || \
		printf "$(RED)Postgres not accessible$(NC)\n"

db-shell: ## Open psql shell inside the Postgres container
	docker exec -it spectra-db psql -U spectra -d spectra

db-reset: ## Drop and recreate the Postgres volume (DESTROYS DATA)
	@printf "$(RED)This will destroy all data in the Postgres volume.$(NC)\n"
	@read -p "Type 'yes' to confirm: " confirm; \
		if [ "$$confirm" = "yes" ]; then \
			$(COMPOSE) down -v; \
			$(COMPOSE) up -d db; \
			printf "$(GREEN)Database reset complete$(NC)\n"; \
		else \
			printf "$(YELLOW)Cancelled$(NC)\n"; \
		fi

# ----------------------------------------------------------------------------
# Migrations & seeding (Alembic)
# ----------------------------------------------------------------------------

.PHONY: migrate migrate-status migrate-rollback migrate-down migrate-base migration seed-db init-db
migrate: ## Apply all pending Alembic migrations (host alembic; run `make dev-up` afterwards so the containerised migrate image catches up)
	@printf "$(BLUE)Applying migrations...$(NC)\n"
	@DATABASE_URL=$(DB_URL) alembic upgrade head
	@printf "$(GREEN)Migrations applied$(NC)\n"

migrate-status: ## Show current Alembic revision
	@DATABASE_URL=$(DB_URL) alembic current

migrate-rollback: ## Roll back one Alembic revision (alias: migrate-down)
	@printf "$(YELLOW)Rolling back one revision...$(NC)\n"
	@DATABASE_URL=$(DB_URL) alembic downgrade -1
	@printf "$(GREEN)Rollback complete$(NC)\n"

migrate-down: migrate-rollback ## Alias for migrate-rollback (Session 3.1 naming)

migrate-base: ## Roll back ALL migrations (DESTRUCTIVE — drops every table)
	@printf "$(RED)This will drop EVERY table managed by alembic.$(NC)\n"
	@read -p "Type 'yes' to confirm: " confirm; \
		if [ "$$confirm" = "yes" ]; then \
			DATABASE_URL=$(DB_URL) alembic downgrade base && \
			printf "$(GREEN)Rolled back to base$(NC)\n"; \
		else \
			printf "$(YELLOW)Cancelled$(NC)\n"; \
		fi

migration: ## Generate a new alembic migration: make migration name="<short_desc>"
	@if [ -z "$(name)" ]; then \
		printf "$(RED)Usage: make migration name=\"<short_desc>\"$(NC)\n"; \
		printf "Example: make migration name=\"add user preferences table\"\n"; \
		exit 1; \
	fi
	@printf "$(BLUE)Generating new migration: %s$(NC)\n" "$(name)"
	@DATABASE_URL=$(DB_URL) alembic revision --autogenerate -m "$(name)"
	@printf "$(GREEN)Migration created. Review the generated file before committing.$(NC)\n"
	@printf "$(YELLOW)Reminder: autogenerate is best-effort — always inspect the upgrade()/downgrade() bodies.$(NC)\n"

seed-db: ## Seed the database with demo data
	@printf "$(BLUE)Seeding demo data...$(NC)\n"
	@DATABASE_URL=$(DB_URL) python3 seed_demo.py
	@printf "$(GREEN)Demo data seeded$(NC)\n"

init-db: db-up migrate seed-db ## Full DB bring-up: start, migrate, seed
	@printf "$(GREEN)Database initialized end-to-end$(NC)\n"

# ----------------------------------------------------------------------------
# Testing
# ----------------------------------------------------------------------------

.PHONY: test test-collect verify-platform
verify-platform: ## Run service and research checks in isolated Python processes
	@python3 scripts/verify_platform.py

test: ## Run the full pytest suite
	@printf "$(BLUE)Running tests...$(NC)\n"
	@python3 -m pytest

test-collect: ## Show what pytest will collect (debug discovery issues)
	@python3 -m pytest --collect-only -q

# ----------------------------------------------------------------------------
# Smoke tests
# ----------------------------------------------------------------------------
#
# Two targets:
#
#   smoke-test-build  — verifies the four blockers fixed in Session 1.5:
#                       all images build, db/redis come up, analysis/lims/web
#                       containers start and respond to /health. Does NOT
#                       run alembic upgrade. This is the regression test
#                       that 1.5 actually owns.
#
#   smoke-test        — the full target including `alembic upgrade head`.
#                       Currently expected to FAIL on migration 0002 because
#                       0001 already creates columns that 0002 tries to add
#                       (genuine schema/migration drift). Phase 3 / Session
#                       3.1 fixes this. Until then, this target is a
#                       regression-test-in-waiting.
#
# Coverage gaps in both targets (deferred to later phases):
#   - celery-worker, celery-beat, flower
#   - minio, prometheus, grafana
# (process_control was added to the smoke test in Session 2.2.)

.PHONY: smoke-test-build smoke-test
smoke-test-build: ## Build images, boot db/redis/analysis/lims/process_control/web, ping /health
	@printf "$(BLUE)=== SPECTRA-Lab build smoke test ===$(NC)\n"
	@printf "Step 1/3: docker compose up -d (db, redis, migrate, analysis, lims, process_control, web)\n"
	@# `migrate` runs alembic upgrade head and exits; the app services
	@# declare depends_on: migrate.service_completed_successfully so they
	@# only boot after migrations succeed.
	@$(COMPOSE) up -d db redis migrate analysis lims process_control web
	@printf "Step 2/3: Waiting for Postgres health...\n"
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12; do \
		if docker exec spectra-db pg_isready -U spectra >/dev/null 2>&1; then \
			printf "  $(GREEN)db ready$(NC)\n"; break; \
		fi; \
		printf "  waiting (%s/12)...\n" "$$i"; sleep 2; \
	done
	@printf "Step 3/3: Probing service health endpoints (up to 60s each)...\n"
	@for service in analysis:8001 lims:8002 process_control:8003 web:3012; do \
		name=$${service%:*}; port=$${service#*:}; \
		printf "  Checking $$name on port $$port..."; \
		ok=0; \
		for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do \
			if curl -sf "http://localhost:$$port/health" >/dev/null 2>&1 || \
			   curl -sf "http://localhost:$$port/" >/dev/null 2>&1; then \
				printf " $(GREEN)OK$(NC)\n"; ok=1; break; \
			fi; \
			sleep 3; \
		done; \
		if [ "$$ok" = "0" ]; then \
			printf " $(RED)FAIL$(NC)\n"; \
			printf "$(RED)Last 50 log lines from spectra-$$name:$(NC)\n"; \
			docker logs --tail 50 spectra-$$name 2>&1 | sed 's/^/    /'; \
			exit 1; \
		fi; \
	done
	@printf "\n$(GREEN)Build smoke test passed.$(NC)\n"
	@printf "Service URLs:\n"
	@printf "  Web:             http://localhost:3012\n"
	@printf "  Analysis:        http://localhost:8001/docs\n"
	@printf "  LIMS:            http://localhost:8002/docs\n"
	@printf "  Process Control: http://localhost:8003/docs\n"
	@printf "  Postgres:        localhost:5435\n"
	@printf "  Redis:           localhost:6381\n"
	@printf "\nNote: services started against an empty DB schema. Endpoints\n"
	@printf "that touch DB will return errors until migrations land (Phase 3).\n"
	@printf "Run 'make dev-down' to stop the stack.\n"

smoke-test: ## Full smoke test (alias for smoke-test-build now that migrations run via the migrate service)
	@$(MAKE) smoke-test-build
	@printf "$(GREEN)Full smoke test passed.$(NC)\n"

# ----------------------------------------------------------------------------
# Native development (Docker fallback)
# ----------------------------------------------------------------------------
#
# This section provides a Docker-free path for running services on the host.
# Docker remains the primary path; this is the documented fallback for when
# Docker is broken (Docker Desktop wedged, disk pressure, etc.) or when you
# want faster inner-loop iteration on a single service.
#
# Prerequisites (one-time):
#   brew bundle install
#
# Quick start:
#   make dev-native-up         # start Postgres + Redis on host (5432 / 6379)
#   make venv-analysis         # create .venv-analysis with uv
#   make serve-analysis        # run analysis service against native Postgres
#
# Port mapping:
#   Native Postgres = 5432 (Homebrew default)
#   Docker Postgres = 5435 (docker-compose.yml)
#   Native Redis    = 6379 (Homebrew default)
#   Docker Redis    = 6381 (docker-compose.yml)
#
# Limitations vs Docker:
#   - No Celery worker / beat / Flower
#   - No MinIO (object storage)
#   - No Prometheus / Grafana
#   - No process_control in compose either way (Session 2.2)
#
# See docs/dev-native.md for the full when/how-to-switch story.

.PHONY: dev-native-up dev-native-down dev-native-status dev-native-reset
dev-native-up: ## (Native fallback) Start Postgres+Redis via brew, ensure DB exists, migrate
	@printf "$(BLUE)Starting native Postgres and Redis via Homebrew services...$(NC)\n"
	@if ! command -v brew >/dev/null 2>&1; then \
		printf "$(RED)Homebrew not found. Install from https://brew.sh first.$(NC)\n"; \
		exit 1; \
	fi
	@brew services start postgresql@15 >/dev/null
	@brew services start redis >/dev/null
	@printf "$(BLUE)Waiting for Postgres to accept connections...$(NC)\n"
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
		if /opt/homebrew/opt/postgresql@15/bin/pg_isready -h localhost -p 5432 >/dev/null 2>&1 || \
		   pg_isready -h localhost -p 5432 >/dev/null 2>&1; then \
			printf "  $(GREEN)Postgres ready on localhost:5432$(NC)\n"; break; \
		fi; \
		printf "  waiting (%s/10)...\n" "$$i"; sleep 1; \
	done
	@printf "$(BLUE)Ensuring spectra role + database exist...$(NC)\n"
	@psql -h localhost -p 5432 -d postgres -tAc \
		"SELECT 1 FROM pg_roles WHERE rolname='spectra'" 2>/dev/null | grep -q 1 || \
		psql -h localhost -p 5432 -d postgres -c \
			"CREATE ROLE spectra WITH LOGIN SUPERUSER PASSWORD 'spectra'" >/dev/null
	@psql -h localhost -p 5432 -d postgres -tAc \
		"SELECT 1 FROM pg_database WHERE datname='spectra'" 2>/dev/null | grep -q 1 || \
		psql -h localhost -p 5432 -d postgres -c \
			"CREATE DATABASE spectra OWNER spectra" >/dev/null
	@printf "  $(GREEN)Role + database OK$(NC)\n"
	@printf "$(BLUE)Applying Alembic migrations against native Postgres...$(NC)\n"
	@printf "$(YELLOW)  NOTE: this will fail until Phase 3 / Session 3.1 fixes\n"
	@printf "  the migration drift in 0002. Use 'make seed-db-native' AFTER\n"
	@printf "  3.1 lands; for now, services boot against an empty schema.$(NC)\n"
	@DATABASE_URL=$(DB_URL_NATIVE) alembic upgrade head 2>&1 | tail -5 || \
		printf "$(YELLOW)  (migration failure expected; see above)$(NC)\n"
	@printf "$(GREEN)Native dev environment ready.$(NC)\n"
	@printf "  Postgres: postgresql://spectra:spectra@localhost:5432/spectra\n"
	@printf "  Redis:    redis://localhost:6379\n"
	@printf "Next: make venv-analysis && make serve-analysis\n"

dev-native-down: ## (Native fallback) Stop native Postgres+Redis (data preserved)
	@printf "$(YELLOW)Stopping native Postgres and Redis...$(NC)\n"
	@brew services stop postgresql@15 >/dev/null 2>&1 || true
	@brew services stop redis >/dev/null 2>&1 || true
	@printf "$(GREEN)Native services stopped (data preserved in brew data dirs)$(NC)\n"

dev-native-status: ## (Native fallback) Show status of native Postgres + Redis
	@printf "$(BLUE)Native service status:$(NC)\n"
	@printf "  Postgres: "
	@if pg_isready -h localhost -p 5432 >/dev/null 2>&1; then \
		printf "$(GREEN)running on localhost:5432$(NC)\n"; \
	else \
		printf "$(RED)not running$(NC)\n"; \
	fi
	@printf "  Redis:    "
	@if redis-cli -h localhost -p 6379 ping >/dev/null 2>&1; then \
		printf "$(GREEN)running on localhost:6379$(NC)\n"; \
	else \
		printf "$(RED)not running$(NC)\n"; \
	fi
	@printf "\n$(BLUE)brew services view:$(NC)\n"
	@brew services list 2>/dev/null | grep -E "postgresql@15|redis" || \
		printf "  (brew services list returned nothing for postgresql@15 / redis)\n"

dev-native-reset: ## (Native fallback) DROP and recreate the spectra database (DESTROYS DATA)
	@printf "$(RED)This will drop the native 'spectra' database and recreate it.$(NC)\n"
	@read -p "Type 'yes' to confirm: " confirm; \
		if [ "$$confirm" = "yes" ]; then \
			psql -h localhost -p 5432 -d postgres -c "DROP DATABASE IF EXISTS spectra"; \
			psql -h localhost -p 5432 -d postgres -c "CREATE DATABASE spectra OWNER spectra"; \
			printf "$(GREEN)Database reset. Run 'make dev-native-up' to remigrate.$(NC)\n"; \
		else \
			printf "$(YELLOW)Cancelled$(NC)\n"; \
		fi

# ----------------------------------------------------------------------------
# Per-service venvs (Native fallback)
# ----------------------------------------------------------------------------
#
# Each service gets its own .venv-<name>/ because the requirements files
# pin conflicting starlette / httpx versions. Sharing a single venv breaks
# at least one service. uv (installed via Brewfile) handles the install
# 10-100x faster than pip.

.PHONY: venv-analysis venv-lims venv-process_control venv-all venv-clean
venv-analysis: ## (Native fallback) Build .venv-analysis with uv from services/analysis/requirements.txt
	@printf "$(BLUE)Creating $(VENV_ANALYSIS)...$(NC)\n"
	@if ! command -v uv >/dev/null 2>&1; then \
		printf "$(RED)uv not found. Run 'brew bundle install' first.$(NC)\n"; \
		exit 1; \
	fi
	@uv venv $(VENV_ANALYSIS) --python 3.11
	@uv pip install --python $(VENV_ANALYSIS)/bin/python \
		-r services/analysis/requirements.txt
	@printf "$(GREEN)$(VENV_ANALYSIS) ready$(NC)\n"

venv-lims: ## (Native fallback) Build .venv-lims with uv from services/lims/requirements.txt
	@printf "$(BLUE)Creating $(VENV_LIMS)...$(NC)\n"
	@if ! command -v uv >/dev/null 2>&1; then \
		printf "$(RED)uv not found. Run 'brew bundle install' first.$(NC)\n"; \
		exit 1; \
	fi
	@uv venv $(VENV_LIMS) --python 3.11
	@uv pip install --python $(VENV_LIMS)/bin/python \
		-r services/lims/requirements.txt
	@printf "$(GREEN)$(VENV_LIMS) ready$(NC)\n"

venv-process_control: ## (Native fallback) Build .venv-process_control with uv
	@printf "$(BLUE)Creating $(VENV_PROCESS_CONTROL)...$(NC)\n"
	@if ! command -v uv >/dev/null 2>&1; then \
		printf "$(RED)uv not found. Run 'brew bundle install' first.$(NC)\n"; \
		exit 1; \
	fi
	@uv venv $(VENV_PROCESS_CONTROL) --python 3.11
	@uv pip install --python $(VENV_PROCESS_CONTROL)/bin/python \
		-r services/process_control/requirements.txt
	@printf "$(GREEN)$(VENV_PROCESS_CONTROL) ready$(NC)\n"

venv-all: venv-analysis venv-lims venv-process_control ## (Native fallback) Build all three per-service venvs
	@printf "$(GREEN)All native venvs built.$(NC)\n"

venv-clean: ## (Native fallback) Remove all .venv-* directories
	@printf "$(YELLOW)Removing native venvs...$(NC)\n"
	@rm -rf $(VENV_ANALYSIS) $(VENV_LIMS) $(VENV_PROCESS_CONTROL)
	@printf "$(GREEN)Native venvs removed$(NC)\n"

# ----------------------------------------------------------------------------
# Service runners (Native fallback)
# ----------------------------------------------------------------------------
#
# Each serve-* target activates the right venv and runs uvicorn with
# --reload bound to the canonical port (8001 / 8002 / 8003). They expect
# `make dev-native-up` to have started Postgres + Redis on host first.

.PHONY: serve-analysis serve-lims serve-process_control serve-web
serve-analysis: ## (Native fallback) Run the Analysis service on http://localhost:8001
	@if [ ! -d "$(VENV_ANALYSIS)" ]; then \
		printf "$(RED)$(VENV_ANALYSIS) not found. Run 'make venv-analysis' first.$(NC)\n"; \
		exit 1; \
	fi
	@printf "$(BLUE)Starting analysis service on http://localhost:8001 (Ctrl-C to stop)$(NC)\n"
	@# analysis uses `from app.X` imports (Dockerfile sets WORKDIR to
	@# .../services/analysis), same as process_control. Native mode mirrors
	@# that by putting services/analysis on PYTHONPATH so `app` resolves; the
	@# repo root (cwd) stays importable for `services.shared.*`. Running
	@# `services.analysis.app.main:app` with PYTHONPATH=. instead fails with
	@# ModuleNotFoundError: No module named 'app'.
	@DATABASE_URL=$(DB_URL_NATIVE) \
		REDIS_URL=redis://localhost:6379 \
		PYTHONPATH=services/analysis \
		$(VENV_ANALYSIS)/bin/uvicorn app.main:app \
			--reload --port 8001 --host 0.0.0.0

serve-lims: ## (Native fallback) Run the LIMS service on http://localhost:8002
	@if [ ! -d "$(VENV_LIMS)" ]; then \
		printf "$(RED)$(VENV_LIMS) not found. Run 'make venv-lims' first.$(NC)\n"; \
		exit 1; \
	fi
	@printf "$(BLUE)Starting LIMS service on http://localhost:8002 (Ctrl-C to stop)$(NC)\n"
	@DATABASE_URL=$(DB_URL_NATIVE) \
		REDIS_URL=redis://localhost:6379 \
		PYTHONPATH=. \
		$(VENV_LIMS)/bin/uvicorn services.lims.app.main:app \
			--reload --port 8002 --host 0.0.0.0

serve-process_control: ## (Native fallback) Run the Process Control service on http://localhost:8003
	@if [ ! -d "$(VENV_PROCESS_CONTROL)" ]; then \
		printf "$(RED)$(VENV_PROCESS_CONTROL) not found. Run 'make venv-process_control' first.$(NC)\n"; \
		exit 1; \
	fi
	@printf "$(BLUE)Starting process_control service on http://localhost:8003 (Ctrl-C to stop)$(NC)\n"
	@# process_control uses `from app.X` imports (Dockerfile sets WORKDIR
	@# to .../services/process_control). Native mode mirrors that by
	@# putting services/process_control on PYTHONPATH so `app` resolves.
	@DATABASE_URL=$(DB_URL_NATIVE) \
		REDIS_URL=redis://localhost:6379 \
		PYTHONPATH=services/process_control \
		$(VENV_PROCESS_CONTROL)/bin/uvicorn app.main:app \
			--reload --port 8003 --host 0.0.0.0

serve-web: ## (Native fallback) Run the Next.js frontend on http://localhost:3012
	@printf "$(BLUE)Starting Next.js dev server on http://localhost:3012 (Ctrl-C to stop)$(NC)\n"
	@if [ ! -d "apps/web/node_modules" ]; then \
		printf "$(BLUE)Installing apps/web npm dependencies (first run)...$(NC)\n"; \
		cd apps/web && npm install; \
	fi
	@cd apps/web && PORT=3012 npm run dev

# ----------------------------------------------------------------------------
# Maintenance
# ----------------------------------------------------------------------------

.PHONY: backup-sync backup-check
backup-sync: ## (Session 6.3) Sync scripts/backup_postgres.sh into the kustomize ConfigMap source.
	@cp scripts/backup_postgres.sh k8s/base/backup/scripts/backup_postgres.sh
	@printf "$(GREEN)synced scripts/backup_postgres.sh → k8s/base/backup/scripts/$(NC)\n"

backup-check: ## (Session 6.3) Fail if the kustomize copy of backup_postgres.sh has drifted from scripts/.
	@if ! diff -q scripts/backup_postgres.sh k8s/base/backup/scripts/backup_postgres.sh >/dev/null 2>&1; then \
		printf "$(RED)backup_postgres.sh has drifted between scripts/ and k8s/base/backup/scripts/.$(NC)\n"; \
		printf "Run: make backup-sync\n"; \
		diff scripts/backup_postgres.sh k8s/base/backup/scripts/backup_postgres.sh || true; \
		exit 1; \
	fi
	@printf "$(GREEN)backup_postgres.sh in sync$(NC)\n"

backup-test: ## (Session 6.3) Run the backup-script smoke test under stub aws/curl/pg_dump.
	@bash scripts/test_backup_postgres.sh

.PHONY: clean
clean: ## Remove Python build artifacts and caches
	@printf "$(YELLOW)Cleaning Python artifacts...$(NC)\n"
	@find . -type d -name __pycache__ -not -path './node_modules/*' -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name '*.pyc' -delete 2>/dev/null || true
	@find . -type f -name .coverage -delete 2>/dev/null || true
	@find . -type f -name coverage.xml -delete 2>/dev/null || true
	@printf "$(GREEN)Cleanup complete$(NC)\n"

# ----------------------------------------------------------------------------
# Backwards-compatible aliases for previous target names
# These will be removed in a future session once tooling is updated. They
# match the old "-session17" suffix that earlier scripts and docs reference.
# ----------------------------------------------------------------------------

.PHONY: db-up-session17 db-down-session17 db-status-session17 db-shell-session17
.PHONY: db-reset-session17 migrate-session17 migrate-status-session17
.PHONY: migrate-rollback-session17 seed-session17 init-session17 test-session17
db-up-session17: db-up                           ## Alias for db-up
db-down-session17: db-down                       ## Alias for db-down
db-status-session17: db-status                   ## Alias for db-status
db-shell-session17: db-shell                     ## Alias for db-shell
db-reset-session17: db-reset                     ## Alias for db-reset
migrate-session17: migrate                       ## Alias for migrate
migrate-status-session17: migrate-status         ## Alias for migrate-status
migrate-rollback-session17: migrate-rollback     ## Alias for migrate-rollback
seed-session17: seed-db                          ## Alias for seed-db
init-session17: init-db                          ## Alias for init-db
test-session17: test                             ## Alias for test
