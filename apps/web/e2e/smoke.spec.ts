import { expect, test } from '@playwright/test'

/**
 * Full-stack smoke (plan Phase 4.5): login → dashboard → one
 * characterization compute POST → LIMS custody round-trip. Everything goes
 * through the web proxy against live backends and the seeded demo org —
 * the same path a real user's browser takes.
 */

const EMAIL = process.env.E2E_EMAIL ?? 'admin@demo.lab'
const PASSWORD = process.env.E2E_PASSWORD ?? 'admin123'

test('login reaches the dashboard', async ({ page }) => {
  await page.goto('/login')
  await page.getByPlaceholder('Email address').fill(EMAIL)
  await page.getByPlaceholder('Password').fill(PASSWORD)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.waitForURL('**/dashboard', { timeout: 30_000 })
  await expect(page.getByText('Platform Capabilities')).toBeVisible({ timeout: 30_000 })
})

test('characterization POST computes through the proxy', async ({ page, request }) => {
  // Authenticate via the same endpoint the UI uses, then exercise a real
  // compute route: the ellipsometry pseudo-nk inversion (pure physics, no
  // fixtures needed).
  const login = await request.post('/api/v1/lims/auth/login', {
    form: { username: EMAIL, password: PASSWORD },
  })
  expect(login.ok()).toBeTruthy()
  const { access_token } = await login.json()

  const res = await request.post('/api/v1/optical/ellipsometry/analyze', {
    headers: { Authorization: `Bearer ${access_token}` },
    data: {
      psi_deg: [30.0, 32.0, 34.0],
      delta_deg: [150.0, 145.0, 140.0],
      angle_of_incidence_deg: 70.0,
      wavelength_nm: [400, 550, 700],
    },
  })
  expect(res.ok()).toBeTruthy()
  const body = await res.json()
  expect(body.n_points).toBe(3)
  expect(body.n).toHaveLength(3)
  expect(body.summary.n_mean).toBeGreaterThan(0)
})

test('LIMS custody round-trip', async ({ request }) => {
  const login = await request.post('/api/v1/lims/auth/login', {
    form: { username: EMAIL, password: PASSWORD },
  })
  expect(login.ok()).toBeTruthy()
  const { access_token } = await login.json()
  const auth = { Authorization: `Bearer ${access_token}` }

  // Create a sample…
  const name = `E2E-Smoke-${Date.now()}`
  const created = await request.post('/api/v1/lims/samples', {
    headers: auth,
    data: { name, material_type: 'Si', location: 'e2e-bench' },
  })
  expect(created.status()).toBe(201)
  const sample = await created.json()

  // …log a custody transfer (schema: services/lims/app/api/custody.py)…
  const custody = await request.post('/api/v1/lims/custody', {
    headers: auth,
    data: {
      sample_id: sample.id,
      to_user: EMAIL,
      location: 'e2e-storage',
      note: 'playwright smoke',
    },
  })
  expect(custody.status()).toBe(201)

  // …and read the chain back.
  const chain = await request.get(`/api/v1/lims/custody?sample_id=${sample.id}`, {
    headers: auth,
  })
  expect(chain.ok()).toBeTruthy()
  const events = await chain.json()
  expect(Array.isArray(events)).toBeTruthy()
  expect(events.length).toBeGreaterThan(0)
  expect(JSON.stringify(events)).toContain('e2e-storage')
})
