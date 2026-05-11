"use client";

import { QueryClientProvider } from '@tanstack/react-query';
import { useState } from 'react';
import { Toaster } from 'sonner';

import { createQueryClient } from '@/lib/queryClient';
import { ErrorBoundary } from '@/components/ErrorBoundary';

// Session 7.1: AuthProvider removed. The auth store hydrates from
// localStorage at module load time (services/web/src/stores/useAuthStore.ts).
//
// Session 7.2: <ErrorBoundary> catches render errors in everything
// below (including Next.js route segments that don't have their own
// error.tsx). <Toaster /> is sonner's mount — required to render the
// transient toasts that queryClient + RecipeEditor fire via toast.*.
export default function ClientLayout({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(createQueryClient);

  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        {children}
        <Toaster richColors position="top-right" closeButton />
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
