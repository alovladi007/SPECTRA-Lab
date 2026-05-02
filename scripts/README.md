# SPECTRA-Lab Scripts

Operational scripts for deployment, maintenance, and one-off code transformations. Historical session-specific scripts have been moved to [`archive/`](archive/) (Session 1.4 of [docs/BUILD_PLAN.md](../docs/BUILD_PLAN.md)).

## Operational Scripts

| Script | Purpose | When to run | Who runs it |
|---|---|---|---|
| [`deploy_master.sh`](deploy_master.sh) | Master deployment automation. Builds Docker images, applies Kubernetes/Helm manifests, runs migrations, executes health checks and smoke tests, and supports rollback. Accepts `[environment] [action]` arguments — environments: `local`/`staging`/`production`; actions: `deploy`/`backup`/`restore`/`rollback`/`health`/`smoke-test`/`logs`/`setup-monitoring`/`setup-ssl`. | Production releases, staging refreshes, scheduled backups, incident rollback. | Release engineer / on-call SRE. |
| [`add_auth_to_routers.py`](add_auth_to_routers.py) | One-off code-rewrite helper that adds JWT authentication, organization-level filtering, and RBAC to FastAPI router endpoints. Designed for adding auth to newly-introduced routers in bulk. | When adding auth to a new router that follows the standard pattern, instead of hand-editing each endpoint. Verify the diff before committing. | Backend engineer. |

## Archived Scripts

[`archive/`](archive/) contains 20 scripts from earlier per-session deliverables:

- 13 `deploy_session*.sh` and `session*_quick_start.sh` files (Sessions 5–14)
- 3 `session*_complete_implementation*.py` rebuild scripts (Sessions 7–8)
- 2 alternate-entry deploy scripts (`deploy_production.sh`, `deploy_complete.sh`) that are not runnable as-is — both contain large blocks of YAML/text concatenated as if they were shell, plus heavy Unicode smart-quote contamination. The canonical deploy script is `deploy_master.sh` at the root.
- `generate_test_data.py` and `dev/generate_session{5,6}_test_data.py` — superseded by [`seed_demo.py`](../seed_demo.py) at the repo root.

These are preserved for historical context only. Do not run them — most reference paths and ports that no longer exist, and several are not syntactically valid.
