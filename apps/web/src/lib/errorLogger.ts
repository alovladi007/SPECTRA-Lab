/**
 * Client-side error logger — Session 7.2.
 *
 * POSTs unhandled render errors and network failures to the analysis
 * service's /api/v1/client-errors endpoint. Fail-silent: a logging
 * failure must never cascade into another render error.
 *
 * Throttled by message hash to avoid hammering the backend if the same
 * component is re-mounted repeatedly with the same crash.
 */

// The analysis service owns the error sink. NEXT_PUBLIC_ANALYSIS_API_URL
// is the same env var the rest of api-client.ts reads, so a deployment
// that has set the var anywhere has it set everywhere.
//
// In the browser, prefer a same-origin relative URL so the Next.js
// rewrite (configured in next.config.js → /api/v1/client-errors) can
// forward to analysis (8001). Hitting the absolute URL would CORS-fail
// because the dev backend doesn't allow the browser origin.
const isBrowser = typeof window !== "undefined";
const ANALYSIS_BASE =
  (typeof process !== "undefined" && process.env?.NEXT_PUBLIC_ANALYSIS_API_URL) ||
  "http://localhost:8001";
const ENDPOINT = isBrowser
  ? "/api/v1/client-errors"
  : `${ANALYSIS_BASE.replace(/\/$/, "")}/api/v1/client-errors`;
const SEEN = new Map<string, number>();
const THROTTLE_MS = 30_000; // same error, 30s window

export interface ClientErrorReport {
  message: string;
  stack?: string;
  /** Component-tree string from React's errorInfo (only present from ErrorBoundary). */
  componentStack?: string;
  url?: string;
  userAgent?: string;
  /** Free-form tag — call site, e.g. "ErrorBoundary" or "queryClient". */
  source?: string;
  timestamp: string;
}

function hashKey(report: ClientErrorReport): string {
  return `${report.source ?? ""}:${report.message}`;
}

export function logClientError(
  err: unknown,
  extra: { componentStack?: string; source?: string } = {},
): void {
  if (typeof window === "undefined") return;

  const error = err instanceof Error ? err : new Error(String(err));
  const report: ClientErrorReport = {
    message: error.message,
    stack: error.stack,
    componentStack: extra.componentStack,
    url: window.location.href,
    userAgent: window.navigator.userAgent,
    source: extra.source,
    timestamp: new Date().toISOString(),
  };

  // Throttle identical messages from the same source.
  const key = hashKey(report);
  const last = SEEN.get(key);
  if (last !== undefined && Date.now() - last < THROTTLE_MS) {
    return;
  }
  SEEN.set(key, Date.now());

  // Best-effort. Never throw out of this function.
  void fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(report),
    // Use keepalive so reports queued during unload still go out.
    keepalive: true,
  }).catch(() => {
    /* swallow — logging failures must not cascade */
  });
}
