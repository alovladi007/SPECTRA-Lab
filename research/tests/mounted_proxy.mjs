// Bundled from the web root for the loopback integration test. Only the test
// page and its assets bypass the application's real Next.js route handlers.
import { createServer } from 'node:http'
import { writeFileSync } from 'node:fs'
import { NextRequest } from 'next/server'
import { GET, POST } from './src/app/api/[...path]/route'

const assets = new Set(['/dashboard/research', '/research.js', '/research.css'])
const server = createServer(async (req, res) => {
  try {
    let response
    if (assets.has(req.url)) {
      response = await fetch(process.env.ANALYSIS_INTERNAL_URL + req.url)
    } else if (
      req.url.startsWith('/api/v1/research/') &&
      ['GET', 'POST'].includes(req.method)
    ) {
      const post = req.method === 'POST'
      const request = new NextRequest(
        'http://127.0.0.1:' + server.address().port + req.url,
        {
          method: req.method,
          headers: req.headers,
          body: post ? req : undefined,
          duplex: 'half',
        },
      )
      response = await (post ? POST : GET)(request)
    } else {
      res.writeHead(404).end()
      return
    }
    const body = Buffer.from(await response.arrayBuffer())
    res.writeHead(response.status, Object.fromEntries(response.headers))
    res.end(body)
  } catch (error) {
    console.error('Test proxy failed', error.name)
    res.writeHead(502).end()
  }
})
server.listen(0, '127.0.0.1', () => {
  writeFileSync(process.argv[2], String(server.address().port))
})
