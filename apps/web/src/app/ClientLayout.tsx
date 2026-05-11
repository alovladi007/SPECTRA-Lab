"use client";

import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useState } from 'react';

// Session 7.1: AuthProvider removed. The auth store hydrates from
// localStorage at module load time (services/web/src/stores/useAuthStore.ts),
// so no provider boundary is needed. QueryClient still needs one
// because react-query carries its cache in component context.
export default function ClientLayout({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(() => new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 60 * 1000, // 1 minute
        refetchOnWindowFocus: false,
      },
    },
  }));

  return (
    <QueryClientProvider client={queryClient}>
      {children}
    </QueryClientProvider>
  );
}
