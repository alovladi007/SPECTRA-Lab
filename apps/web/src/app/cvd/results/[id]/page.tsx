"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cvdApi } from "@/lib/api/cvd";
import { Measurement } from "@/components/cvd/RunMeasurements";
import { RunDetailMap } from "@/components/cvd/RunDetailMap";
import {
  Fields,
  RunAccess,
  ReadFailure,
  SaveRecord,
  checkResult,
  checkRun,
  quantity,
  timeLabel,
  type Scope,
} from "@/components/cvd/RunDetailShared";

export default function ResultPage() {
  const { id } = useParams<{ id: string }>();
  const resultId = id.toLowerCase();
  return (
    <RunAccess recordId={resultId}>
      {(scope) => <ResultRecord scope={scope} id={resultId} />}
    </RunAccess>
  );
}

function ResultRecord({ scope, id }: { scope: Scope; id: string }) {
  const query = useQuery({
    queryKey: [...scope.key, "result", id],
    queryFn: async () => {
      const result = checkResult(await cvdApi.getResult(id), scope.org);
      if (result.id !== id) throw Error("Invalid result ID");
      if (!result.run)
        checkRun(await cvdApi.getRun(result.run_id), scope.org, result.run_id);
      return result;
    },
    retry: false,
  });
  const back = (
    <Link
      href="/cvd/runs"
      className="inline-flex items-center gap-2 text-sm text-blue-700 hover:underline"
    >
      <ArrowLeft size={15} />
      All runs
    </Link>
  );
  if (query.isPending)
    return (
      <>
        {back}
        <p role="status">Loading result…</p>
      </>
    );
  if (query.isError)
    return (
      <>
        {back}
        <ReadFailure
          title="This result could not be loaded."
          retry={() => void query.refetch()}
        />
      </>
    );

  const result = query.data;
  const composition = Object.entries(result.composition ?? {});
  const mean = result.thickness_nm;
  const predicted = result.vm_predicted_thickness_nm;
  const confidence = result.vm_confidence;
  const residual =
    typeof mean === "number" && typeof predicted === "number"
      ? Number((mean - predicted).toPrecision(10))
      : null;
  return (
    <>
      {back}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="min-w-0 space-y-2">
          <h1 className="text-3xl font-bold">CVD result</h1>
          <p className="text-sm text-muted-foreground break-all">{id}</p>
          <Link
            className="inline-block text-sm font-medium text-blue-700 underline [overflow-wrap:anywhere]"
            href={"/cvd/runs/" + result.run_id}
          >
            View run {result.run?.run_number || result.run_id}
          </Link>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button
            variant="outline"
            type="button"
            size="sm"
            disabled={query.isFetching}
            onClick={() => void query.refetch()}
          >
            <RefreshCw className="mr-2" size={15} />
            Refresh
          </Button>
          <SaveRecord name={"cvd-result-" + id} data={result}>
            Export result JSON
          </SaveRecord>
        </div>
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Film measurements</CardTitle>
          <CardDescription>
            A dash means no recorded value. Times are local.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <Measurement result={result} />
          <Fields
            items={[
              ["Adhesion test method", result.adhesion_test_method || null],
              ["Last updated", timeLabel(result.updated_at)],
              ["Run ID", result.run_id],
              ["Lot", result.run?.lot_id || null],
            ]}
          />
          {composition.length > 0 && (
            <div className="space-y-3">
              <h2 className="font-semibold">Reported composition</h2>
              <Fields
                items={composition.map(([name, value]) => [
                  name,
                  quantity(value),
                ])}
              />
            </div>
          )}
        </CardContent>
      </Card>
      <RunDetailMap points={result.thickness_map?.points} />
      {(predicted != null || confidence != null) && (
        <Card>
          <CardHeader>
            <CardTitle>Virtual metrology</CardTitle>
            <CardDescription>
              The residual is the reported mean thickness minus the prediction.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Fields
              items={[
                ["Predicted thickness", quantity(predicted, " nm")],
                ["Model confidence (0–1)", quantity(confidence)],
                ["Thickness residual", quantity(residual, " nm")],
              ]}
            />
          </CardContent>
        </Card>
      )}
    </>
  );
}
