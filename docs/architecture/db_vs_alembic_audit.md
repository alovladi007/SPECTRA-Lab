# db/ vs alembic/ audit — Session 3.1 Part 2

**Date:** 2026-05-09
**Status:** ✅ Resolved. `db/` deleted; CI guardrail added.

## Summary

The two directories are **massively divergent**. `db/` represents an old or speculative schema design that doesn't match what the application actually uses. `alembic/versions/` is the canonical schema, matching `services/shared/db/models.py` and what every running service expects. **Recommendation: delete `db/` outright.**

## Mechanical inspection

```
db/
├── migrations/
│   ├── 001_initial_schema.sql   (602 lines)
│   └── 002_complete_schema.sql  (577 lines)
```

Both `.sql` files have **Unicode smart-quote contamination**: `–` instead of `--` (comment markers), `"` instead of `"` (quoted identifiers), `'` instead of `'` (string literals). Same disease that was in `services/instruments/` (archived in Session 2.5) and the original Makefile (rewritten in Session 1.4). Neither file is runnable as-is — `psql` would reject them on the first identifier quote.

## Table-set divergence

`db/001_initial_schema.sql` declares 18 tables:

```
approvals, attachments, audit_log, calibrations, instruments,
materials, measurements, methods, ml_models, notebook_entries,
organizations, projects, recipes, results, runs, samples,
spc_control_limits, users
```

`alembic/versions/20251026_1200_0001_initial_schema.py` declares 23 tables:

```
api_keys, attachments, calibrations, custody_events, devices,
eln_entries, feature_sets, instruments, materials, ml_models,
organizations, recipe_approvals, recipes, results, runs,
samples, signatures, sops, spc_alerts, spc_points, spc_series,
users, wafers
```

**Tables only in `db/`** (not in alembic, not in shared DB models):

- `projects`        — application has no concept of projects
- `methods`         — application has no `methods` table; recipes carry the method
- `measurements`    — application uses `runs` + `results` instead
- `notebook_entries` — application uses `eln_entries` (different name, different schema)
- `approvals`       — application uses `recipe_approvals` + `signatures`
- `audit_log`       — single table; alembic 0005 introduced richer `audit_logs`
- `spc_control_limits` — application stores limits inside `spc_series` (alembic 0001/0002)

**Tables only in alembic** (not in db/):

- `api_keys, custody_events, devices, eln_entries, feature_sets,`
- `recipe_approvals, signatures, sops, spc_alerts, spc_points,`
- `spc_series, wafers`

These are all real, used by the application. Their absence from `db/` is the strongest signal that `db/` is from before this design solidified.

## Conclusion

`db/` represents a **superseded** schema design from before the SPC + LIMS + custody work landed. It has no users — neither `make migrate` nor any application code references it. Search:

```
$ grep -r "db/migrations" --include="*.py" --include="*.yml" --include="*.yaml" --include="Makefile" .
(no matches)
```

The build plan's three options for resolution:

| Option | Verdict |
|---|---|
| (a) Equivalent (just different formats) | **No** — different table sets entirely |
| (b) Divergent (one has changes the other doesn't) | **Partially** — but db/ only has stale designs, no new schema worth porting |
| (c) `db/` is older and should be deleted | **Yes** |

## Recommendation

**Delete `db/migrations/*.sql` and the `db/` directory.** Add a CI guardrail (per build-plan task 10) that fails any future PR adding files under `db/`. Document the deletion in this file.

## Resolution (2026-05-09)

User confirmed the delete recommendation.

Action taken:

- `db/migrations/001_initial_schema.sql` — deleted via `git rm`
- `db/migrations/002_complete_schema.sql` — deleted via `git rm`
- `db/` directory — gone
- `.github/workflows/ci.yml` — added a `db-guardrail` job that fails any
  future PR that re-introduces a `db/` directory at the repo root.
  `db-guardrail` is in the CI Status job's `needs:` list so the
  aggregate status reflects guardrail violations.

If a future change genuinely needs a `db/` tree (e.g. for non-Alembic
schema artifacts that don't fit elsewhere), update `db-guardrail` in
`ci.yml` AND amend this document with the rationale.
