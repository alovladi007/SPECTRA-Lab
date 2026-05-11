/**
 * Skeleton placeholder — Session 7.2.
 *
 * Tailwind-only, no external dep. Use sparingly: shape the skeleton
 * like the eventual content so the layout doesn't reflow on data
 * arrival.
 *
 *   <Skeleton className="h-4 w-32" />        // single line
 *   <Skeleton className="h-32 w-full" />     // card body
 *
 * The `SkeletonText` and `SkeletonCard` helpers cover the common
 * patterns the codebase already wants.
 */

import React from "react";

export interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
  className?: string;
}

export function Skeleton({ className = "", ...rest }: SkeletonProps) {
  const base = "animate-pulse rounded-md bg-gray-200 dark:bg-gray-700";
  return <div role="status" aria-label="Loading" className={`${base} ${className}`.trim()} {...rest} />;
}

/** Multi-line text skeleton: ``<SkeletonText lines={3} />``. */
export function SkeletonText({ lines = 3, className = "" }: { lines?: number; className?: string }) {
  return (
    <div className={`space-y-2 ${className}`.trim()}>
      {Array.from({ length: lines }).map((_, i) => (
        <Skeleton
          key={i}
          // Last line is shorter for a more text-like silhouette.
          className={`h-4 ${i === lines - 1 ? "w-3/4" : "w-full"}`}
        />
      ))}
    </div>
  );
}

/** Card skeleton: title bar + a few text lines. */
export function SkeletonCard({ className = "" }: { className?: string }) {
  return (
    <div
      className={`rounded-lg border border-gray-200 bg-white dark:bg-gray-900 dark:border-gray-800 p-4 space-y-3 ${className}`.trim()}
    >
      <Skeleton className="h-5 w-1/3" />
      <SkeletonText lines={3} />
    </div>
  );
}
