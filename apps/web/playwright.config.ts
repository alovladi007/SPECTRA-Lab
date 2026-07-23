import { defineConfig } from '@playwright/test'

/**
 * E2E smoke configuration (plan Phase 4.5 / Definition-of-DONE).
 *
 * The suite drives the REAL stack through the dev proxy: web on
 * E2E_BASE_URL (default the :3011 dev proxy) forwarding to live analysis
 * and LIMS backends with a seeded database. No mocks anywhere — a passing
 * smoke means login, the dashboard, a characterization compute POST, and
 * the LIMS custody round-trip all work end to end.
 */
export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['github'], ['list']] : [['list']],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? 'http://localhost:3011',
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
})
