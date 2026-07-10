"use client";

/**
 * Auth store — Session 7.1.
 *
 * Replaces apps/web/src/contexts/AuthContext.tsx. The shape of the
 * exported `User` interface and the four read fields (`user`, `tokens`,
 * `loading`, `isAuthenticated`) plus the two actions (`login`,
 * `logout`) intentionally match the old context API so consumers can
 * migrate by swapping the import. `useAuth` is preserved as a wrapper
 * around `useAuthStore` that returns a flat object with the same keys.
 *
 * Why Zustand over Context here:
 *   - Components that only read `isAuthenticated` no longer re-render
 *     when `tokens` rotate (Context re-renders every consumer on any
 *     value change). With the selector form, each useAuthStore call
 *     subscribes to a single slice.
 *   - localStorage hydration happens once at module load instead of
 *     in a useEffect, so the first paint sees the correct auth state
 *     and ProtectedRoute doesn't flash its loading spinner for
 *     authed sessions.
 *   - Logout from anywhere (e.g. a 401 interceptor) no longer needs
 *     to thread through a provider — just call useAuthStore.getState().logout().
 */

import { create } from "zustand";
import { shallow } from "zustand/shallow";

export interface User {
  id: string;
  email: string;
  name: string;
  role: "admin" | "pi" | "engineer" | "technician" | "viewer";
  organization_id: string;
}

interface AuthTokens {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
}

interface AuthState {
  user: User | null;
  tokens: AuthTokens | null;
  /** True only during the initial localStorage rehydration. */
  loading: boolean;
  isAuthenticated: boolean;

  login: (email: string, password: string) => Promise<void>;
  logout: () => void;
  /**
   * Exchange the stored refresh token for a fresh access + refresh pair.
   * Resolves on success (state + localStorage updated); on a hard auth failure
   * it logs out (so the route guard bounces to /login) and rejects. Network
   * errors reject WITHOUT logging out (the session may still be valid).
   */
  refresh: () => Promise<void>;

  /** Internal: rehydrate from localStorage. Called once at module load. */
  _hydrate: () => void;
}

const STORAGE_KEY_TOKENS = "auth_tokens";
const STORAGE_KEY_USER = "auth_user";

/**
 * True if the JWT's `exp` is in the past (or the token is unparseable).
 * Pure client-side check — not a security boundary (the server still
 * validates every request), just a UX guard so we don't render protected
 * UI with a dead token and immediately bounce on the first 401.
 */
function isAccessTokenExpired(accessToken: string): boolean {
  try {
    const payload = JSON.parse(atob(accessToken.split(".")[1]));
    if (typeof payload.exp !== "number") return false;
    // 10s skew so we don't keep a token that's about to expire mid-flight.
    return payload.exp * 1000 <= Date.now() + 10_000;
  } catch {
    return true;
  }
}

/**
 * Build the User object from an access token's claims. Not a verification —
 * the server validates every request; this is just to populate the UI. Shared
 * by `login` and `refresh` so the two stay in lockstep.
 */
function userFromAccessToken(accessToken: string): User {
  const payload = JSON.parse(atob(accessToken.split(".")[1]));
  return {
    id: payload.sub,
    email: payload.email,
    name: payload.email.split("@")[0],
    role: payload.role,
    // The canonical platform token uses the `org` claim; fall back to
    // `org_id` for any legacy token shape.
    organization_id: payload.org ?? payload.org_id,
  };
}

/**
 * Read auth state from localStorage. Returns `null` for both fields if
 * either is missing or unparseable. Stale half-written data is cleared
 * so the next session starts clean.
 */
function readPersistedAuth(): { user: User | null; tokens: AuthTokens | null } {
  if (typeof window === "undefined") {
    return { user: null, tokens: null };
  }
  const rawTokens = window.localStorage.getItem(STORAGE_KEY_TOKENS);
  const rawUser = window.localStorage.getItem(STORAGE_KEY_USER);
  if (!rawTokens || !rawUser) {
    return { user: null, tokens: null };
  }
  try {
    return { tokens: JSON.parse(rawTokens), user: JSON.parse(rawUser) };
  } catch {
    window.localStorage.removeItem(STORAGE_KEY_TOKENS);
    window.localStorage.removeItem(STORAGE_KEY_USER);
    return { user: null, tokens: null };
  }
}

export const useAuthStore = create<AuthState>((set, get) => ({
  user: null,
  tokens: null,
  loading: true,
  isAuthenticated: false,

  _hydrate: () => {
    const { user, tokens } = readPersistedAuth();

    // No usable session persisted.
    if (!tokens?.access_token || !tokens?.refresh_token) {
      set({ user: null, tokens: null, loading: false, isAuthenticated: false });
      return;
    }

    // The refresh token is dead too → the session is unrecoverable; clear it so
    // we don't optimistically trust it and get bounced on the first 401.
    if (isAccessTokenExpired(tokens.refresh_token)) {
      if (typeof window !== "undefined") {
        window.localStorage.removeItem(STORAGE_KEY_TOKENS);
        window.localStorage.removeItem(STORAGE_KEY_USER);
      }
      set({ user: null, tokens: null, loading: false, isAuthenticated: false });
      return;
    }

    // Access token still valid → authenticated right away.
    if (!isAccessTokenExpired(tokens.access_token)) {
      set({ user, tokens, loading: false, isAuthenticated: true });
      return;
    }

    // Access token expired but the refresh token is still good: keep the
    // session and silently renew. Stay `loading` so ProtectedRoute shows a
    // spinner (not the page, not a /login redirect) until the new access token
    // lands — so no child fires an authed fetch with the dead token.
    set({ user, tokens, loading: true, isAuthenticated: true });
    if (typeof window !== "undefined") {
      void get()
        .refresh()
        .catch(() => {
          // refresh() already logs out on a hard auth failure; for a transient
          // (network) failure just stop the spinner — the guard/UI can retry.
          set({ loading: false });
        });
    } else {
      set({ loading: false });
    }
  },

  login: async (email: string, password: string) => {
    // LIMS owns the auth endpoint. Go through the same-origin Next.js
    // rewrite (/api/v1/lims/* → :8002/api/* in next.config.js) instead of
    // hitting http://localhost:8002 directly — the absolute URL is
    // cross-origin from the dev server and trips CORS, and it doesn't work
    // at all from inside the web container. So this resolves to
    // :8002/api/auth/login via the proxy.
    const response = await fetch("/api/v1/lims/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ username: email, password }),
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || "Login failed");
    }

    const tokens: AuthTokens = await response.json();
    const user = userFromAccessToken(tokens.access_token);

    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_KEY_TOKENS, JSON.stringify(tokens));
      window.localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(user));
    }
    set({ user, tokens, loading: false, isAuthenticated: true });
  },

  refresh: async () => {
    const { tokens } = get();
    if (!tokens?.refresh_token) {
      get().logout();
      throw new Error("No refresh token");
    }

    // Network errors propagate WITHOUT clearing the session (transient); only a
    // real auth rejection (non-2xx) means the refresh token is dead.
    const response = await fetch("/api/v1/lims/auth/refresh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: tokens.refresh_token }),
    });

    if (!response.ok) {
      get().logout();
      throw new Error("Session expired");
    }

    const next: AuthTokens = await response.json();
    const user = userFromAccessToken(next.access_token);
    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_KEY_TOKENS, JSON.stringify(next));
      window.localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(user));
    }
    set({ user, tokens: next, loading: false, isAuthenticated: true });
  },

  logout: () => {
    // Best-effort SERVER-SIDE revocation before clearing local state: blacklist
    // this session's access + refresh jtis so the tokens die platform-wide
    // (before this, "logout" was cosmetic — the access token stayed valid to
    // exp and the refresh token for up to 7 days). Fire-and-forget: local
    // logout must never block on the network.
    const tokens = get().tokens;
    if (typeof window !== "undefined" && tokens?.access_token) {
      void fetch("/api/v1/lims/auth/logout", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${tokens.access_token}`,
        },
        body: JSON.stringify({ refresh_token: tokens.refresh_token ?? null }),
        keepalive: true, // survives page navigation right after logout
      }).catch(() => {
        /* revocation is best-effort; the 15-min exp still bounds exposure */
      });
    }
    if (typeof window !== "undefined") {
      window.localStorage.removeItem(STORAGE_KEY_TOKENS);
      window.localStorage.removeItem(STORAGE_KEY_USER);
    }
    set({ user: null, tokens: null, loading: false, isAuthenticated: false });
  },
}));

// Hydrate once at module load. Safe to run on the server — _hydrate
// no-ops via the `typeof window` guard inside readPersistedAuth.
useAuthStore.getState()._hydrate();

/**
 * Drop-in replacement for the old `useAuth()` hook. New code should
 * prefer slice selectors:
 *
 *   const isAuthenticated = useAuthStore((s) => s.isAuthenticated);
 *
 * That keeps re-renders minimal. The flat-object form below subscribes
 * to all state and is fine for small consumers (ProtectedRoute, the
 * login page) but should not be used in deep render trees.
 */
export function useAuth() {
  // Shallow-equality the destructured slice so a new object identity
  // each render doesn't trigger spurious re-renders.
  return useAuthStore(
    (s) => ({
      user: s.user,
      tokens: s.tokens,
      loading: s.loading,
      isAuthenticated: s.isAuthenticated,
      login: s.login,
      logout: s.logout,
      refresh: s.refresh,
    }),
    shallow,
  );
}
