/**
 * React Query client — Session 7.2.
 *
 * Pulled out of ClientLayout so the retry config + global onError hook
 * are testable in isolation and so non-React code (e.g. one-shot CLI
 * scripts in tests) can use the same defaults.
 *
 * Policy:
 *   - GET queries: retry 3× with exponential backoff capped at 30s.
 *     React Query's default retry function would back off forever on
 *     network errors during a flaky transition — capping at 30s keeps
 *     the UI responsive after the network comes back.
 *   - Mutations: NO automatic retry. POST/PUT/DELETE that retry blindly
 *     can corrupt data (e.g. double-charged, duplicate runs created).
 *     Mutation callers handle retry in onError if it's safe.
 *   - 4xx errors are NOT retried even on the GET path (the server's
 *     answer won't change by asking again).
 *   - Every query error fires a sonner toast AND adds a Notification
 *     to useNotificationsStore so failures are reviewable later.
 */

import { QueryCache, QueryClient, MutationCache } from "@tanstack/react-query";
import { toast } from "sonner";

import { useNotificationsStore } from "@/stores";
import { logClientError } from "./errorLogger";

/** True for HTTP errors with a 4xx status — these don't benefit from retry. */
function isClientError(err: unknown): boolean {
  if (typeof err !== "object" || err === null) return false;
  const status = (err as { status?: number; response?: { status?: number } }).status
    ?? (err as { response?: { status?: number } }).response?.status;
  return typeof status === "number" && status >= 400 && status < 500;
}

function getErrorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  if (typeof err === "string") return err;
  return "Request failed";
}

function reportQueryError(err: unknown, label: string) {
  const message = getErrorMessage(err);
  // Transient toast for visibility.
  toast.error(label, { description: message });
  // Persistent log for the notification tray.
  useNotificationsStore.getState().add({
    level: "error",
    title: label,
    body: message,
  });
  logClientError(err, { source: `queryClient:${label}` });
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 60 * 1000, // 1 minute
        refetchOnWindowFocus: false,
        retry: (failureCount, error) => {
          if (isClientError(error)) return false;
          return failureCount < 3;
        },
        // Exponential backoff: 1s, 2s, 4s, ... capped at 30s.
        retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 30_000),
      },
      mutations: {
        retry: false, // see policy comment above
      },
    },
    queryCache: new QueryCache({
      onError: (err) => reportQueryError(err, "Network request failed"),
    }),
    mutationCache: new MutationCache({
      onError: (err) => reportQueryError(err, "Action failed"),
    }),
  });
}
