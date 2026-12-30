import { expect, test } from '@playwright/test'

import { readdirSync } from 'node:fs'
import { join } from 'node:path'

// Cover new dashboard areas automatically. Parameterized pages need a real
// record identifier and belong in workflow tests with known fixtures.
function routes(folder: string, prefix = '/dashboard'): string[] {
  return readdirSync(folder, { withFileTypes: true }).flatMap(entry => {
    if (entry.name === 'page.tsx') return [prefix]
    if (!entry.isDirectory() || ['[', '_', '@'].some(c => entry.name.startsWith(c))) return []
    const route = entry.name.startsWith('(') ? prefix : prefix + '/' + entry.name
    return routes(join(folder, entry.name), route)
  })
}
const PAGES = routes(join(__dirname, '..', 'src', 'app', 'dashboard')).sort()

test('all dashboard pages render without fatal errors', async ({ page }) => {
  test.setTimeout(Math.max(300_000, 10_000 * PAGES.length))
  expect(PAGES).toContain('/dashboard/research')
  console.log('Dashboard routes under test', PAGES.length)
  // login once
  await page.goto('/login')
  await page.getByPlaceholder('Email address').fill(process.env.E2E_EMAIL || 'admin@demo.lab')
  await page.getByPlaceholder('Password').fill(process.env.E2E_PASSWORD || 'admin123')
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.waitForURL('**/dashboard', { timeout: 30_000 })

  const failures: string[] = []
  let crashed = false
  page.on('crash', () => { crashed = true })
  page.on('response', response => {
    const url = new URL(response.url())
    if (process.env.SPECTRA_ROUTE_AUDIT && response.status() >= 400 && url.pathname.startsWith('/api/')) {
      console.log('API review', new URL(page.url()).pathname, response.status(), url.pathname)
    }
    if (response.status() >= 500 && url.pathname.startsWith('/api/')) {
      failures.push(new URL(page.url()).pathname + ' → ' + url.pathname + ' HTTP ' + response.status())
    }
  })
  for (const path of PAGES) {
    const errors: string[] = []
    const onErr = (e: Error) => errors.push(e.message)
    page.on('pageerror', onErr)
    try {
      // Reuse the landing page after sign-in to avoid cancelling in-flight reads.
      const resp = path === '/dashboard' ? undefined : await page.goto(path, { waitUntil: 'domcontentloaded', timeout: 30_000 })
      await page.waitForTimeout(1200)
      const body = await page.textContent('body')
      if (resp && resp.status() >= 400) failures.push(`${path}: HTTP ${resp.status()}`)
      else if (!new URL(page.url()).pathname.startsWith('/dashboard')) failures.push(path + ' left dashboard')
      else if (body?.includes('Application error') || body?.includes('Unhandled Runtime Error'))
        failures.push(`${path}: error boundary`)
      else if (errors.length) failures.push(`${path}: pageerror ${errors[0].slice(0, 80)}`)
    } catch (e) {
      failures.push(`${path}: ${(e as Error).message.slice(0, 80)}`)
    } finally {
      page.off('pageerror', onErr)
    }
    if (crashed || page.isClosed()) {
      failures.push(path + ' stopped the browser page')
      break
    }
  }
  expect(failures, failures.join('\n')).toEqual([])
})
