/**
 * Root segment loading skeleton — Session 7.2.
 *
 * Next.js renders this while the segment's Server Components are
 * suspended. Shaped like the dashboard tiles so the layout doesn't
 * snap on data arrival.
 */

import { SkeletonCard } from "@/components/ui/Skeleton";

export default function RootLoading() {
  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-7xl mx-auto space-y-4">
        <div className="h-8 w-48 bg-gray-200 rounded animate-pulse" aria-hidden />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
        </div>
      </div>
    </div>
  );
}
