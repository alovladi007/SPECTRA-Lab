/**
 * WebSocket base-URL resolution (Phase 3.3).
 *
 * Next.js rewrites cannot proxy WebSockets, so WS connections cannot be
 * page-relative like REST calls. Resolution order:
 *   1. NEXT_PUBLIC_WS_URL — explicit deploy-time base (e.g. wss://ws.example.com)
 *   2. On an https page: wss://<page-host> (TLS ingress terminating WS)
 *   3. Dev fallback: ws://localhost:<servicePort>
 */
export function wsBase(servicePort: number): string {
  if (process.env.NEXT_PUBLIC_WS_URL) return process.env.NEXT_PUBLIC_WS_URL;
  if (typeof window !== "undefined" && window.location.protocol === "https:") {
    return `wss://${window.location.host}`;
  }
  return `ws://localhost:${servicePort}`;
}
