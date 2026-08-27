"use client";

import { QueryClientProvider } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { usePathname } from 'next/navigation';
import { Toaster } from 'sonner';

import { createQueryClient } from '@/lib/queryClient';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import ProtectedRoute from '@/components/ProtectedRoute';
import { initAxe } from '@/lib/a11y';
import { useTokenRefresh } from '@/hooks/useTokenRefresh';

// Public routes: /login, and /auth/callback (the SSO landing page — it
// ARRIVES unauthenticated by definition, carrying the freshly minted
// tokens in the URL fragment; guarding it bounced every SSO login back
// to /login before the tokens could be stored). Everything else requires
// a session — the
// app's home (/) just redirects to /dashboard. Listed here so the guard below
// can let the login page through without a redirect loop.
const PUBLIC_PATHS = new Set([
  '/', '/platform', '/security', '/pricing', '/contact',  // marketing site
  '/login', '/auth/callback', '/forgot-password', '/reset-password', '/confirm-email',
]);

// Session 7.1: AuthProvider removed. The auth store hydrates from
// localStorage at module load time (services/web/src/stores/useAuthStore.ts).
//
// Session 7.2: <ErrorBoundary> catches render errors in everything
// below (including Next.js route segments that don't have their own
// error.tsx). <Toaster /> is sonner's mount — required to render the
// transient toasts that queryClient + RecipeEditor fire via toast.*.
export default function ClientLayout({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(createQueryClient);
  const pathname = usePathname();

  // Silent session renewal: refresh the 15-min access token before it expires
  // so an active user is never bounced to /login mid-session.
  useTokenRefresh();

  // Session 7.3: mount @axe-core/react in dev only. The initAxe()
  // helper no-ops in production builds; tree-shaking removes the
  // import there.
  useEffect(() => {
    void initAxe();
  }, []);

  // Gate every authed route at the root so an expired/absent session redirects
  // to /login instead of rendering pages that fire doomed authed fetches (raw
  // 401s, e.g. the SPC MES page). This is the single guard for the whole app —
  // dashboard AND the non-dashboard segments (/samples, /system, /process-
  // control, /cvd, …). /login is exempt so login itself can render.
  const isPublic = PUBLIC_PATHS.has(pathname ?? '');
  const guarded = isPublic ? children : <ProtectedRoute>{children}</ProtectedRoute>;

  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        {guarded}
        <Toaster richColors position="top-right" closeButton />
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
