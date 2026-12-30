import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { once } from 'node:events'
import { proxyFetch } from '../src/lib/proxy-fetch.ts'

// Drop a real connection after accepting the request, before any headers
// reach the proxy. The next request should be the same read, never a write.
const hits = new Map()
const server = createServer((req, res) => {
  const key = req.method + ' ' + req.url
  const count = (hits.get(key) || 0) + 1
  hits.set(key, count)
  if (req.url === '/error') return res.writeHead(503).end('unavailable')
  if (count === 1 || req.url === '/down') return req.socket.destroy()
  res.writeHead(200).end(req.headers['x-test'] || 'missing')
})
server.listen(0, '127.0.0.1')
await once(server, 'listening')
try {
  const base = 'http://127.0.0.1:' + server.address().port
  for (const method of ['GET', 'HEAD']) {
    const response = await proxyFetch(base + '/notifications?limit=5', { method, headers: { 'x-test': 'ok' } })
    assert.equal(response.status, 200)
    assert.equal(await response.text(), method === 'GET' ? 'ok' : '')
    assert.equal(hits.get(method + ' /notifications?limit=5'), 2)
  }
  for (const method of ['POST', 'PUT', 'PATCH', 'DELETE']) {
    await assert.rejects(proxyFetch(base + '/submit', { method, body: 'payload' }))
    assert.equal(hits.get(method + ' /submit'), 1)
  }
  const response = await proxyFetch(base + '/error', { method: 'GET' })
  assert.equal(response.status, 503)
  assert.equal(await response.text(), 'unavailable')
  assert.equal(hits.get('GET /error'), 1)
  await assert.rejects(proxyFetch(base + '/down', { method: 'GET' }))
  assert.equal(hits.get('GET /down'), 2)
  await assert.rejects(proxyFetch(base + '/cancel', { method: 'GET', signal: AbortSignal.abort() }))
  assert.equal(hits.has('GET /cancel'), false)
  console.log('Passed proxy read recovery, write protection, cancellation and retry limits')
} finally {
  server.close()
  server.closeAllConnections()
}
