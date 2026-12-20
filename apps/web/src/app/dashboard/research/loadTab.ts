export type Load = (
  url: string,
  body?: unknown,
  signal?: AbortSignal,
) => Promise<unknown>

// Decode at most two atlas blocks at once. Return only the active tab's
// records so visiting a new area releases the previous decoded datasets.
export async function loadTab(
  keys: readonly string[],
  fetcher: Load,
  signal: AbortSignal,
) {
  const records: Record<string, unknown> = {}
  let next = 0
  async function worker() {
    while (next < keys.length) {
      signal.throwIfAborted()
      const key = keys[next++]
      const value = await fetcher('/atlas/' + key, undefined, signal)
      signal.throwIfAborted()
      if (value == null) throw Error('Missing research dataset: ' + key)
      records[key] = value
    }
  }
  await Promise.all([worker(), worker()])
  return records
}
