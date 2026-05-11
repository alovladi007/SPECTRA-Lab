"use client";

/**
 * Dev-only axe-core runtime — Session 7.3.
 *
 * Imports and runs @axe-core/react ONLY when:
 *   - process.env.NODE_ENV === "development", AND
 *   - we're in the browser (not SSR).
 *
 * Findings land in the browser console. Tree-shaken out of production
 * by Next.js because the import is gated.
 *
 * Mounted by ClientLayout via `useEffect(() => { initAxe(); }, [])`.
 * Idempotent — guards against double-mount in React StrictMode.
 */

let initialized = false;

export async function initAxe(): Promise<void> {
  if (typeof window === "undefined") return;
  if (process.env.NODE_ENV !== "development") return;
  if (initialized) return;
  initialized = true;

  try {
    const [React, ReactDOM, axeImport] = await Promise.all([
      import("react"),
      import("react-dom"),
      import("@axe-core/react"),
    ]);
    // The default export is the init function.
    const axe = (axeImport as { default: (a: unknown, b: unknown, c: number) => void }).default;
    // 1000ms throttle so axe doesn't run on every keystroke.
    axe(React, ReactDOM, 1000);
    // Helpful breadcrumb so devs know the audit is live.
    // eslint-disable-next-line no-console
    console.info("[a11y] @axe-core/react initialised (dev only).");
  } catch (err) {
    // eslint-disable-next-line no-console
    console.warn("[a11y] axe-core/react failed to initialise", err);
  }
}
