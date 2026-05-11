"use client";

/**
 * Global render error boundary — Session 7.2.
 *
 * Catches errors thrown during render anywhere below it, logs to the
 * analysis service's /api/v1/client-errors endpoint, and renders a
 * friendly fallback instead of the React red-screen / blank-white.
 *
 * Must be a class component — React's error-boundary contract
 * (getDerivedStateFromError + componentDidCatch) is class-only.
 *
 * This complements Next.js App Router's per-segment error.tsx files:
 *   - This boundary catches errors in the top-level ClientLayout shell
 *     (Toaster, QueryClient wiring) where a segment error.tsx wouldn't
 *     see them.
 *   - Per-segment error.tsx files give nicer per-route fallbacks.
 *   - Both fire logClientError, so duplicates are throttled by hash.
 */

import React from "react";
import { logClientError } from "@/lib/errorLogger";

interface Props {
  children: React.ReactNode;
  /** Override the fallback for nested usage (e.g. a tighter panel). */
  fallback?: React.ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends React.Component<Props, State> {
  state: State = { hasError: false, error: null };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    logClientError(error, {
      componentStack: info.componentStack ?? undefined,
      source: "ErrorBoundary",
    });
  }

  handleReload = () => {
    if (typeof window !== "undefined") {
      window.location.reload();
    }
  };

  handleReset = () => {
    this.setState({ hasError: false, error: null });
  };

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }
    if (this.props.fallback !== undefined) {
      return this.props.fallback;
    }
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50 p-6">
        <div className="max-w-md w-full bg-white rounded-lg shadow-lg p-6 space-y-4">
          <div className="flex items-center gap-3">
            <div className="flex-shrink-0 h-10 w-10 rounded-full bg-red-100 flex items-center justify-center">
              <svg
                className="h-6 w-6 text-red-600"
                fill="none"
                viewBox="0 0 24 24"
                strokeWidth={2}
                stroke="currentColor"
                aria-hidden="true"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"
                />
              </svg>
            </div>
            <div>
              <h1 className="text-lg font-semibold text-gray-900">Something went wrong</h1>
              <p className="text-sm text-gray-500">
                The error has been reported. You can try reloading the page or returning
                to the dashboard.
              </p>
            </div>
          </div>

          {this.state.error?.message ? (
            <pre className="text-xs text-gray-500 bg-gray-50 rounded p-2 max-h-32 overflow-auto whitespace-pre-wrap break-words">
              {this.state.error.message}
            </pre>
          ) : null}

          <div className="flex gap-2">
            <button
              type="button"
              onClick={this.handleReload}
              className="flex-1 inline-flex justify-center rounded-md bg-indigo-600 px-3 py-2 text-sm font-semibold text-white shadow-sm hover:bg-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              Reload
            </button>
            <button
              type="button"
              onClick={this.handleReset}
              className="flex-1 inline-flex justify-center rounded-md bg-white px-3 py-2 text-sm font-semibold text-gray-900 ring-1 ring-inset ring-gray-300 hover:bg-gray-50"
            >
              Try again
            </button>
          </div>
        </div>
      </div>
    );
  }
}
