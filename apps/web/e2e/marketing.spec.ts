/**
 * Marketing site guard: the five public pages render with their headline
 * content and no auth redirect, and the primary nav works. Runs logged
 * OUT on purpose — these pages must be reachable by the world.
 */
import { expect, test } from '@playwright/test'

const PAGES: Array<[string, string]> = [
  ['/', 'The instrument-to-insight platform'],
  ['/platform', 'From raw signal to signed record'],
  ['/security', 'Built like the audit is tomorrow'],
  ['/pricing', 'Priced like infrastructure'],
  ['/contact', 'Start with one method'],
]

for (const [path, headline] of PAGES) {
  test(`marketing page ${path} renders publicly`, async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(String(e)))
    await page.goto(path)
    // No auth bounce: still on the marketing path, not /login.
    await expect(page).toHaveURL(new RegExp(`${path === '/' ? '/$' : path}`))
    await expect(page.getByText(headline, { exact: false }).first()).toBeVisible()
    expect(errors).toEqual([])
  })
}

test('marketing nav reaches the app sign-in', async ({ page }) => {
  await page.goto('/')
  // Two 'Sign in' links exist (nav + footer) — click the nav one.
  await page.getByRole('link', { name: 'Sign in' }).first().click()
  await expect(page).toHaveURL(/\/login/)
})
