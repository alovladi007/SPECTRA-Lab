import { expect, test } from '@playwright/test'

const PAGES = [
  '/dashboard', '/dashboard/lims/samples', '/dashboard/lims/eln', '/dashboard/lims/sops',
  '/dashboard/lims/custody', '/dashboard/lims/reports', '/dashboard/lims/signatures',
  '/dashboard/lims/fair-export', '/dashboard/equipment', '/dashboard/spc',
  '/dashboard/manufacturing/cvd', '/dashboard/manufacturing/pvd', '/dashboard/manufacturing/cmp',
  '/dashboard/manufacturing/diffusion', '/dashboard/manufacturing/oxidation',
  '/dashboard/manufacturing/spc', '/dashboard/manufacturing/calibration',
  '/dashboard/electrical/four-point-probe', '/dashboard/electrical/hall-effect',
  '/dashboard/optical/ellipsometry', '/dashboard/optical/uv-vis-nir',
  '/dashboard/structural/xrd', '/dashboard/chemical/surface-analysis',
  '/dashboard/ml/vm-models', '/dashboard/simulation/batch', '/dashboard/stdf',
]

test('all dashboard pages render without fatal errors', async ({ page }) => {
  test.setTimeout(300_000)
  // login once
  await page.goto('/login')
  await page.getByPlaceholder('Email address').fill('admin@demo.lab')
  await page.getByPlaceholder('Password').fill('admin123')
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.waitForURL('**/dashboard', { timeout: 30_000 })

  const failures: string[] = []
  for (const path of PAGES) {
    const errors: string[] = []
    const onErr = (e: Error) => errors.push(e.message)
    page.on('pageerror', onErr)
    try {
      const resp = await page.goto(path, { waitUntil: 'domcontentloaded', timeout: 30_000 })
      await page.waitForTimeout(1200)
      const body = await page.textContent('body')
      if (!resp || resp.status() >= 500) failures.push(`${path}: HTTP ${resp?.status()}`)
      else if (body?.includes('Application error') || body?.includes('Unhandled Runtime Error'))
        failures.push(`${path}: error boundary`)
      else if (errors.length) failures.push(`${path}: pageerror ${errors[0].slice(0, 80)}`)
    } catch (e) {
      failures.push(`${path}: ${(e as Error).message.slice(0, 80)}`)
    }
    page.off('pageerror', onErr)
  }
  expect(failures, failures.join('\n')).toEqual([])
})
