"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import { Measurement } from "@/components/cvd/RunMeasurements";
import { cvdApi, type CVDRun } from "@/lib/api/cvd";
import {
  checkResult,
  inProgress,
  ReadFailure,
  type Scope,
} from "./RunDetailShared";

export function RunDetailMeasurements({
  scope,
  run,
}: {
  scope: Scope;
  run: CVDRun;
}) {
  const query = useQuery({
    queryKey: [...scope.key, "run-results", run.id, run.status],
    queryFn: async () => {
      const results = await cvdApi.getResultsForRun(run.id);
      if (!Array.isArray(results)) throw Error("Invalid result list");
      return results.map((row) => checkResult(row, scope.org, run.id));
    },
    retry: false,
    refetchInterval: (q) =>
      inProgress(run.status) && q.state.status !== "error" ? 5000 : false,
  });
  if (query.isPending)
    return (
      <p role="status" className="text-sm">
        Loading measurements…
      </p>
    );
  if (query.isError)
    return (
      <ReadFailure
        title="Run measurements could not be loaded."
        retry={() => void query.refetch()}
      />
    );
  if (!query.data.length)
    return (
      <p className="text-sm text-muted-foreground">
        No result has been recorded for this run.
      </p>
    );
  return (
    <div className="space-y-4">
      {query.data.map((r) => (
        <div className="space-y-3" key={r.id}>
          <Measurement result={r} />
          <Link
            className="inline-flex items-center gap-2 text-sm font-medium text-blue-700 underline"
            href={"/cvd/results/" + r.id}
          >
            View result details <ArrowRight size={15} />
          </Link>
        </div>
      ))}
    </div>
  );
}
