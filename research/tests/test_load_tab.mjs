import assert from 'node:assert/strict'
import { loadTab } from '../../apps/web/src/app/dashboard/research/loadTab.ts'

const controller = new AbortController()
let peak = 0,
  running = 0
const read = async (url, body, signal) => {
  assert.equal(signal, controller.signal)
  assert.equal(body, undefined)
  peak = Math.max(peak, ++running)
  await new Promise((resolve) => setTimeout(resolve, 3))
  running--
  return url
}
const keys = ['population', 'geometry', 'links', 'families', 'portable']
const screen = await loadTab(keys, read, controller.signal)
assert.equal(peak, 2)
for (const k of keys) assert.equal(screen[k], '/atlas/' + k)
const next = await loadTab(['layers'], read, controller.signal)
assert.deepEqual(next, { layers: '/atlas/layers' })

// Discard stale results even when a decoder cannot interrupt its current task.
let starts = 0
const stale = loadTab(
  keys,
  async () => {
    starts++
    return 'old'
  },
  controller.signal,
)
controller.abort()
await assert.rejects(stale, { name: 'AbortError' })
assert.equal(starts, 2)
await assert.rejects(loadTab(keys, read, controller.signal), {
  name: 'AbortError',
})
await assert.rejects(
  loadTab(['layers'], async () => null, new AbortController().signal),
  /layers/,
)
console.log(
  'Bounded loading, cancellation, missing data and tab isolation passed.',
)
