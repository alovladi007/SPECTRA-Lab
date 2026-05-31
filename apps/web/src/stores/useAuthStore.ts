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
    // Drop an obviously-dead token (expired, or from a previous backend
    // whose users no longer exist after the schema reconciliation) at
    // hydration time rather than optimistically trusting it and getting
    // bounced to /login by the first 401. Expiry is a cheap local check;
    // a structurally-broken token also fails decode and is cleared.
    if (tokens?.access_token && isAccessTokenExpired(tokens.access_token)) {
      if (typeof window !== "undefined") {
        window.localStorage.removeItem(STORAGE_KEY_TOKENS);
        window.localStorage.removeItem(STORAGE_KEY_USER);
      }
      set({ user: null, tokens: null, loading: false, isAuthenticated: false });
      return;
    }
    set({ user, tokens, loading: false, isAuthenticated: !!user && !!tokens });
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

    // Decode JWT payload (not a verification — that's the server's job).
    // atob is browser-native; .split('.')[1] is the base64url payload.
    const payload = JSON.parse(atob(tokens.access_token.split(".")[1]));

    const user: User = {
      id: payload.sub,
      email: payload.email,
      name: payload.email.split("@")[0],
      role: payload.role,
      // The canonical platform token uses the `org` claim; fall back to
      // `org_id` for any legacy token shape.
      organization_id: payload.org ?? payload.org_id,
    };

    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_KEY_TOKENS, JSON.stringify(tokens));
      window.localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(user));
    }
    set({ user, tokens, loading: false, isAuthenticated: true });
  },

  logout: () => {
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
    }),
    shallow,
  );
}
