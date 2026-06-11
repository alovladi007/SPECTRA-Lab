"use client";

import { useEffect } from "react";

import { useAuthStore } from "@/stores";

/**
 * Silent session renewal. Access tokens live only 15 minutes; this keeps an
 * active session alive by exchanging the refresh token for a fresh access token
 * shortly before the current one expires, so the user is never bounced to
 * /login mid-session.
 *
 * Two triggers:
 *  - a timer scheduled to fire ~2 min before the access token's `exp`, then
 *    rescheduled against each new token; and
 *  - window focus / tab visibility, to catch wake-from-sleep where the timer
 *    couldn't fire (e.g. laptop closed past expiry).
 *
 * Mounted once, high in the tree (ClientLayout). A hard refresh failure logs
 * the user out inside the store (the route guard then redirects to /login).
 */

const REFRESH_LEAD_MS = 120_000; // renew 2 minutes before expiry
const MIN_DELAY_MS = 5_000; // never schedule a near-zero timeout (avoids a hot loop)

function msUntilExpiry(token: string): number | null {
  try {
    const payload = JSON.parse(atob(token.split(".")[1]));
    if (typeof payload.exp !== "number") return null;
    return payload.exp * 1000 - Date.now();
  } catch {
    return null;
  }
}

export function useTokenRefresh(): void {
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let cancelled = false;

    const schedule = () => {
      if (cancelled) return;
      const { tokens } = useAuthStore.getState();
      if (!tokens?.access_token || !tokens?.refresh_token) return;
      const ms = msUntilExpiry(tokens.access_token);
      if (ms === null) return;
      const delay = Math.max(ms - REFRESH_LEAD_MS, MIN_DELAY_MS);
      timer = setTimeout(async () => {
        if (cancelled) return;
        try {
          await useAuthStore.getState().refresh();
        } catch {
          // refresh() logs out on a hard auth failure; nothing to do here.
        }
        schedule(); // reschedule against the new token
      }, delay);
    };

    schedule();

    // Wake-from-sleep / refocus: if the token is at or near expiry, renew now.
    const onWake = async () => {
      if (cancelled) return;
      const { tokens } = useAuthStore.getState();
      if (!tokens?.access_token || !tokens?.refresh_token) return;
      const ms = msUntilExpiry(tokens.access_token);
      if (ms !== null && ms < REFRESH_LEAD_MS) {
        if (timer) clearTimeout(timer);
        try {
          await useAuthStore.getState().refresh();
        } catch {
          // handled in refresh()
        }
        schedule();
      }
    };

    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, []);
}
