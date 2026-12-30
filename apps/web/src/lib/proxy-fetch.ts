/** An idle upstream may close its socket just as Node reuses it. Only
 * repeat a bodyless read that failed before any response was received.
 * Never replay a write, an HTTP error, an abort, or a streaming response.
 */
export async function proxyFetch(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init)
  } catch (error) {
    const code = (error as { cause?: { code?: string } } | null)?.cause?.code
    if (
      (init.method !== 'GET' && init.method !== 'HEAD') ||
      init.body != null || init.signal?.aborted ||
      (code !== 'UND_ERR_SOCKET' && code !== 'ECONNRESET')
    ) throw error
    return fetch(url, init)
  }
}
