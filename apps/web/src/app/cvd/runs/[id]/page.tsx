"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cvdApi, type CVDRun } from "@/lib/api/cvd";
import { RunDetailMeasurements } from "@/components/cvd/RunDetailMeasurements";
import { RunDetailTelemetry } from "@/components/cvd/RunDetailTelemetry";
import {
  Fields,
  RunAccess,
  ReadFailure,
  SaveRecord,
  Status,
  checkRun,
  inProgress,
  quantity,
  timeLabel,
  useRegisteredTools,
  type Scope,
} from "@/components/cvd/RunDetailShared";

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const runId = id.toLowerCase();
  return (
    <RunAccess recordId={runId}>
      {(scope) => <RunRecord scope={scope} id={runId} />}
    </RunAccess>
  );
}

function RunRecord({ scope, id }: { scope: Scope; id: string }) {
  const client = useQueryClient();
  const tools = useRegisteredTools(scope);
  const query = useQuery({
    queryKey: [...scope.key, "run", id],
    queryFn: async () => checkRun(await cvdApi.getRun(id), scope.org, id),
    retry: false,
    refetchInterval: (q) =>
      q.state.status !== "error" &&
      q.state.data &&
      inProgress(q.state.data.status)
        ? 5000
        : false,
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
        <p role="status">Loading run…</p>
      </>
    );
  if (query.isError)
    return (
      <>
        {back}
        <ReadFailure
          title="This run could not be loaded."
          retry={() => void query.refetch()}
        />
      </>
    );

  const run: CVDRun & {
    error_code?: string | null;
    error_message?: string | null;
  } = query.data;
  const instrument = tools.isSuccess
    ? tools.data.get(run.instrument_id)
    : undefined;
  const recipe = run.recipe;
  function refresh() {
    void query.refetch();
    void tools.refetch();
    for (const kind of ["run-results", "telemetry"]) {
      void client.invalidateQueries({ queryKey: [...scope.key, kind, id] });
    }
  }

  return (
    <>
      {back}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="min-w-0 space-y-2">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-3xl font-bold [overflow-wrap:anywhere]">
              {run.run_number || "CVD run"}
            </h1>
            <Status state={run.status} />
          </div>
          <p className="text-sm text-muted-foreground break-all">{id}</p>
          {inProgress(run.status) && (
            <p className="text-sm text-muted-foreground">
              Run status refreshes every five seconds.
            </p>
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          <Button
            variant="outline"
            size="sm"
            type="button"
            onClick={refresh}
            disabled={query.isFetching}
          >
            <RefreshCw className="mr-2" size={15} />
            Refresh
          </Button>
          <SaveRecord name={"cvd-run-" + id} data={run}>
            Export run JSON
          </SaveRecord>
        </div>
      </div>
      {(run.error_code || run.error_message) && (
        <div className="border border-red-300 bg-red-50 text-red-950 p-4 rounded-md [overflow-wrap:anywhere]">
          <p className="font-medium">Recorded error {run.error_code}</p>
          {run.error_message && (
            <p className="mt-1 whitespace-pre-wrap">{run.error_message}</p>
          )}
        </div>
      )}
      <Card>
        <CardHeader>
          <CardTitle>Run record</CardTitle>
          <CardDescription>
            Times are local. A dash means the record has no value.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <Fields
            items={[
              ["Instrument", instrument || run.instrument_id],
              ["Process mode", run.process_mode?.name || run.process_mode_id],
              ["Lot", run.lot_id || null],
              ["Wafer IDs", run.wafer_ids.join(", ") || null],
              ["Created", timeLabel(run.created_at)],
              ["Started", timeLabel(run.start_time)],
              ["Ended", timeLabel(run.end_time)],
              ["Duration", quantity(run.duration_seconds, " s")],
              ["Actual temperature", quantity(run.actual_temperature_c, " °C")],
              ["Actual pressure", quantity(run.actual_pressure_pa, " Pa")],
              ["Actual process time", quantity(run.actual_time_s, " s")],
              ["Operator ID", run.operator_id],
            ]}
          />
          {tools.isError && (
            <p role="alert" className="text-sm text-amber-800">
              Instrument name unavailable. The run includes its instrument ID.
            </p>
          )}
          {(instrument || run.process_mode?.name) && (
            <details className="text-sm">
              <summary className="cursor-pointer font-medium">
                Instrument and process mode IDs
              </summary>
              <div className="mt-3">
                <Fields
                  items={[
                    ["Instrument ID", run.instrument_id],
                    ["Process mode ID", run.process_mode_id],
                  ]}
                />
              </div>
            </details>
          )}
          {run.notes && (
            <div>
              <h2 className="text-sm font-medium">Run notes</h2>
              <p className="mt-1 whitespace-pre-wrap [overflow-wrap:anywhere]">
                {run.notes}
              </p>
            </div>
          )}
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Film measurements</CardTitle>
          <CardDescription>
            Open a result to review its thickness map, composition and
            predictions when available.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <RunDetailMeasurements scope={scope} run={run} />
        </CardContent>
      </Card>
      <RunDetailTelemetry scope={scope} run={run} />
      <Card>
        <CardHeader>
          <CardTitle>Linked recipe</CardTitle>
          <CardDescription className="break-all">
            {run.cvd_recipe_id}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {recipe ? (
            <>
              <Fields
                items={[
                  ["Recipe", recipe.name],
                  ["Film target", recipe.film_target || null],
                  [
                    "Thickness target",
                    quantity(recipe.thickness_target_nm, " nm"),
                  ],
                  [
                    "Uniformity target",
                    quantity(recipe.uniformity_target_pct, "%"),
                  ],
                ]}
              />
              <details>
                <summary className="cursor-pointer text-sm font-medium">
                  Current recipe parameters and steps
                </summary>
                <p className="my-2 text-sm text-muted-foreground">
                  The linked recipe may have changed since the run.
                </p>
                <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-all rounded-md bg-muted p-4 text-xs">
                  {JSON.stringify(
                    {
                      temperature_profile: recipe.temperature_profile,
                      pressure_setpoints: recipe.pressure_setpoints,
                      gas_flows: recipe.gas_flows,
                      plasma_settings: recipe.plasma_settings,
                      recipe_steps: recipe.recipe_steps,
                    },
                    null,
                    2,
                  )}
                </pre>
              </details>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">
              The run includes a recipe ID only.
            </p>
          )}
        </CardContent>
      </Card>
    </>
  );
}
