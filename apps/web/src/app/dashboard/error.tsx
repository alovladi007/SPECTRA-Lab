"use client";

import { useEffect } from "react";
import { logClientError } from "@/lib/errorLogger";

export default function DashboardError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    logClientError(error, { source: "app/dashboard/error.tsx" });
  }, [error]);

  return (
    <div className="p-6">
      <div className="max-w-md bg-white rounded-lg shadow p-6 space-y-3">
        <h2 className="text-base font-semibold text-gray-900">
          The dashboard failed to load
        </h2>
        <p className="text-sm text-gray-500">{error.message || "An unexpected error occurred."}</p>
        <button
          type="button"
          onClick={reset}
          className="inline-flex justify-center rounded-md bg-indigo-600 px-3 py-2 text-sm font-semibold text-white hover:bg-indigo-500"
        >
          Try again
        </button>
      </div>
    </div>
  );
}
