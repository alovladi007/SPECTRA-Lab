# Archived Session Documents

These markdown files were originally produced as per-session deliverables at the repo root between November 2024 and November 2025. They were moved here on 2026-05-01 (Session 1.1 of [BUILD_PLAN.md](../../BUILD_PLAN.md)) because they had become contradictory and stale — multiple "complete" / "final" reports for the same module, references to ports and commands that no longer exist, etc.

They are preserved as historical context only. **Do not treat any file in this directory as authoritative.** For current operational guidance, see [TROUBLESHOOTING.md](../../../TROUBLESHOOTING.md) and [README.md](../../../README.md).

## Files

- **[API_CONNECTION_FIX.md](API_CONNECTION_FIX.md)** — Debugging postmortem (2025-11-14) resolving frontend↔backend CVD API 404s via a `NEXT_PUBLIC_ANALYSIS_API_URL` fix and a Next.js proxy update.

- **[CVD_INTEGRATION_COMPLETE.md](CVD_INTEGRATION_COMPLETE.md)** — Status report (2025-11-14) inventorying the first wave of CVD frontend integration: 5 new pages, 6 metric components, WebSocket hookup, 12 files created. Superseded by `CVD_INTEGRATION_FINAL.md`.

- **[CVD_INTEGRATION_FINAL.md](CVD_INTEGRATION_FINAL.md)** — Follow-up enhancement notes (2025-11-14) adding 6 metric components (ThicknessGauge, StressBar, AdhesionChip, WaferMap, AlertList, RealTimeMonitor) into the existing CVD workspace. More current than `CVD_INTEGRATION_COMPLETE.md`.

- **[CVD_PLATFORM_COMPLETION_SUMMARY.md](CVD_PLATFORM_COMPLETION_SUMMARY.md)** — Comprehensive CVD platform implementation reference (2025-11-13, 817 lines): 37+ variants, 6 backend modules, physics simulators (MOCVD/AACVD), feature store, model registry. The most useful CVD file in this archive if you need historical context, but predates several later changes.

- **[CVD_QUICKSTART_GUIDE.md](CVD_QUICKSTART_GUIDE.md)** — How-to setup guide (2025-11-14) with seed-and-launch steps. Commands and ports referenced are stale; do not follow as-is.

- **[DIFFUSION_DATA_SEEDED.md](DIFFUSION_DATA_SEEDED.md)** — Postmortem (2025-11-14) on fixing the diffusion MES page that was rendering zeros, by populating the DB with 4 furnaces, 5 recipes, 14 runs, telemetry, and results.

- **[FINAL_INTEGRATION_STATUS.md](FINAL_INTEGRATION_STATUS.md)** — Status report (2025-11-16) confirming merge of the `claude/platform-analysis` branch (20 commits) into `main`, with CI/CD, Kubernetes, auth, rate limiting, and audit logging added.

- **[INTEGRATION_COMPLETE.md](INTEGRATION_COMPLETE.md)** — Companion to `FINAL_INTEGRATION_STATUS.md`: detailed summary of the 48-file, 10,028-line merge including GitHub Actions, K8s, security middleware, SPC/FDC/R2R controls, FAIR/PDF exports, Deal-Grove physics, and a 1,485-line test suite.

- **[MASTER_IMPLEMENTATION_GUIDE.md](MASTER_IMPLEMENTATION_GUIDE.md)** — Architecture/design specification (2024-11-13, version 2.0, 1,753 lines) for the CVD platform. Predates much of the implementation; treat as design intent, not as-built documentation.

- **[REPOSITORY_CLEANUP_SUMMARY.md](REPOSITORY_CLEANUP_SUMMARY.md)** — Cleanup record (2025-11-16) documenting an earlier round of archiving: 13 session directories and 5 module directories (588 files, ~10MB) moved to `.archive/`, root reduced from 53 to 32 items.

- **[SECTION_7_IMPLEMENTATION_STATUS.md](SECTION_7_IMPLEMENTATION_STATUS.md)** — Feature-tracking doc on Ion Implantation + RTP frontend completion: 3 of 11 components done (~31%), ~15 hours estimated to complete. Useful as a Process Control UI scope reference.

- **[SYSTEM_STATUS.md](SYSTEM_STATUS.md)** — Operational snapshot (2025-11-14) declaring "FULLY OPERATIONAL & CONNECTED" with services on 3012/8001 and seeded CVD data.

- **[TROUBLESHOOTING_session17.md](TROUBLESHOOTING_session17.md)** — Original root-level `TROUBLESHOOTING.md` from Session 17 (last updated 2025-11-09). A debugging postmortem for a Docker port-mapping issue on port 5433. Stale — references ports and Makefile targets that have since changed. Replaced at the root by the renamed `LOCALHOST_ACCESS.md`.

## Note on `LOCALHOST_ACCESS.md`

`LOCALHOST_ACCESS.md` (2025-11-17) was the most current and accurate operational doc among the root markdowns. Rather than archive it, it was renamed to [`TROUBLESHOOTING.md`](../../../TROUBLESHOOTING.md) at the repository root, where it serves as the canonical local-development reference until Phase 1.3 of the build plan rewrites it.
