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
DB_URL ?= postgresql+psycopg://spectra:spectra@localhost:5435/spectra

# Repo-root docker-compose file (the only compose file).
COMPOSE := docker compose -f docker-compose.yml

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
	@printf "\nCanonical DATABASE_URL: $(DB_URL)\n"
	@printf "Override with: DATABASE_URL=... make <target>\n"

# ----------------------------------------------------------------------------
# Development environment (Docker)
# ----------------------------------------------------------------------------

.PHONY: dev-up dev-down dev-logs dev-status
dev-up: ## Start all services (db, redis, analysis, lims, web, etc.) via docker compose
	@printf "$(BLUE)Starting SPECTRA-Lab development stack...$(NC)\n"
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

.PHONY: migrate migrate-status migrate-rollback seed-db init-db
migrate: ## Apply all pending Alembic migrations
	@printf "$(BLUE)Applying migrations...$(NC)\n"
	@DATABASE_URL=$(DB_URL) alembic upgrade head
	@printf "$(GREEN)Migrations applied$(NC)\n"

migrate-status: ## Show current Alembic revision
	@DATABASE_URL=$(DB_URL) alembic current

migrate-rollback: ## Roll back one Alembic revision
	@printf "$(YELLOW)Rolling back one revision...$(NC)\n"
	@DATABASE_URL=$(DB_URL) alembic downgrade -1
	@printf "$(GREEN)Rollback complete$(NC)\n"

seed-db: ## Seed the database with demo data
	@printf "$(BLUE)Seeding demo data...$(NC)\n"
	@DATABASE_URL=$(DB_URL) python3 seed_demo.py
	@printf "$(GREEN)Demo data seeded$(NC)\n"

init-db: db-up migrate seed-db ## Full DB bring-up: start, migrate, seed
	@printf "$(GREEN)Database initialized end-to-end$(NC)\n"

# ----------------------------------------------------------------------------
# Testing
# ----------------------------------------------------------------------------

.PHONY: test test-collect
test: ## Run the full pytest suite
	@printf "$(BLUE)Running tests...$(NC)\n"
	@python3 -m pytest

test-collect: ## Show what pytest will collect (debug discovery issues)
	@python3 -m pytest --collect-only -q

# ----------------------------------------------------------------------------
# Maintenance
# ----------------------------------------------------------------------------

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
