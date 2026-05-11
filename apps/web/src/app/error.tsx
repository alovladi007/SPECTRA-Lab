"use client";

/**
 * Root segment error boundary — Session 7.2.
 *
 * Next.js App Router fires this when a Server / Client Component in
 * the root segment throws during render. The `reset` prop re-attempts
 * the segment's render — useful for transient errors (e.g. a flaky
 * data fetch resolved on retry).
 *
 * The global <ErrorBoundary> in ClientLayout.tsx is the safety net
 * one level higher; this file gives a route-aware fallback that keeps
 * the rest of the app shell mounted.
 */

import { useEffect } from "react";
import { logClientError } from "@/lib/errorLogger";

export default function RootError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    logClientError(error, { source: "app/error.tsx" });
  }, [error]);

  return (
    <div className="min-h-screen flex items-center justify-center bg-gray-50 p-6">
      <div className="max-w-md w-full bg-white rounded-lg shadow-lg p-6 space-y-4">
        <h1 className="text-lg font-semibold text-gray-900">
          We hit an error rendering this page
        </h1>
        <p className="text-sm text-gray-500">
          The error has been reported. Try again, or reload the page.
        </p>
        {error.message ? (
          <pre className="text-xs text-gray-500 bg-gray-50 rounded p-2 max-h-32 overflow-auto whitespace-pre-wrap break-words">
            {error.message}
            {error.digest ? `\n\nDigest: ${error.digest}` : ""}
          </pre>
        ) : null}
        <div className="flex gap-2">
          <button
            type="button"
            onClick={reset}
            className="flex-1 inline-flex justify-center rounded-md bg-indigo-600 px-3 py-2 text-sm font-semibold text-white shadow-sm hover:bg-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            Try again
          </button>
          <button
            type="button"
            onClick={() => {
              if (typeof window !== "undefined") window.location.reload();
            }}
            className="flex-1 inline-flex justify-center rounded-md bg-white px-3 py-2 text-sm font-semibold text-gray-900 ring-1 ring-inset ring-gray-300 hover:bg-gray-50"
          >
            Reload
          </button>
        </div>
      </div>
    </div>
  );
}
