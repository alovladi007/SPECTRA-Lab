"use client";

import { QueryClientProvider } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { Toaster } from 'sonner';

import { createQueryClient } from '@/lib/queryClient';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { initAxe } from '@/lib/a11y';
import { useTokenRefresh } from '@/hooks/useTokenRefresh';

// Session 7.1: AuthProvider removed. The auth store hydrates from
// localStorage at module load time (services/web/src/stores/useAuthStore.ts).
//
// Session 7.2: <ErrorBoundary> catches render errors in everything
// below (including Next.js route segments that don't have their own
// error.tsx). <Toaster /> is sonner's mount — required to render the
// transient toasts that queryClient + RecipeEditor fire via toast.*.
export default function ClientLayout({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(createQueryClient);

  // Silent session renewal: refresh the 15-min access token before it expires
  // so an active user is never bounced to /login mid-session.
  useTokenRefresh();

  // Session 7.3: mount @axe-core/react in dev only. The initAxe()
  // helper no-ops in production builds; tree-shaking removes the
  // import there.
  useEffect(() => {
    void initAxe();
  }, []);

  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        {children}
        <Toaster richColors position="top-right" closeButton />
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
