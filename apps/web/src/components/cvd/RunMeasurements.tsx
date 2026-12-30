"use client";

import { useState } from "react";
import Link from "next/link";
import { checkResult, inProgress } from "./RunDetailShared";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { cvdApi, type CVDResult, type CVDRun } from "@/lib/api/cvd";

function scalar(value: unknown, unit = "") {
  return typeof value === "number" && Number.isFinite(value)
    ? String(value) + unit
    : "—";
}

export function Measurement({ result }: { result: CVDResult }) {
  const points = result.thickness_map?.points;
  const radial = Array.isArray(points)
    ? points.filter(
        (p) =>
          p &&
          Number.isFinite(p.r_mm) &&
          p.r_mm >= 0 &&
          Number.isFinite(p.theta_deg) &&
          Number.isFinite(p.thickness_nm),
      )
    : [];
  const metadata = [
    ["Film", result.film_material || "—"],
    ["Wafer", result.wafer_id ?? "—"],
    ["Mean thickness", scalar(result.thickness_nm, " nm")],
    ["Standard deviation", scalar(result.thickness_std_nm, " nm")],
    ["Uniformity", scalar(result.uniformity_pct, "%")],
    ["Film stress", scalar(result.stress_mpa, " MPa")],
    ["Refractive index", scalar(result.refractive_index)],
    ["Adhesion score", scalar(result.adhesion_score)],
    ["Defects", scalar(result.defect_count)],
    [
      "Recorded disposition",
      result.pass_fail == null ? "—" : result.pass_fail ? "Pass" : "Fail",
    ],
  ];
  return (
    <article className="space-y-3 border-t pt-4 break-words">
      <p className="font-medium">
        {result.source === "simulated"
          ? "Simulated result"
          : result.source === "submitted"
            ? "Submitted result"
            : "Result origin unspecified"}
      </p>
      <p className="text-xs text-muted-foreground">
        Measurement time{" "}
        {result.measurement_timestamp
          ? new Date(result.measurement_timestamp).toLocaleString()
          : "unavailable"}{" "}
        · Recorded {new Date(result.created_at).toLocaleString()}
      </p>
      <dl className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
        {metadata.map(([name, value]) => (
          <div key={name} className="min-w-0">
            <dt className="text-xs text-muted-foreground">{name}</dt>
            <dd className="font-medium tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {radial.length > 0 && (
        <details>
          <summary className="cursor-pointer">
            Radial thickness readings ({radial.length} of{" "}
            {Array.isArray(points) ? points.length : 0} points)
          </summary>
          <div className="max-h-60 overflow-auto">
            <table className="text-sm text-left w-full tabular-nums">
              <thead>
                <tr>
                  <th>Radius (mm)</th>
                  <th>Angle (°)</th>
                  <th>Thickness (nm)</th>
                </tr>
              </thead>
              <tbody>
                {radial.map((p, i) => (
                  <tr key={i}>
                    <td>{p.r_mm}</td>
                    <td>{p.theta_deg}</td>
                    <td>{p.thickness_nm}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </article>
  );
}

export default function RunMeasurements({
  userId,
  runs,
  organizationId,
}: {
  userId: string;
  runs: CVDRun[];
  organizationId: string;
}) {
  const [choice, setChoice] = useState("");
  const preferred =
    runs.find((r) => r.status.toLowerCase() === "succeeded") || runs[0];
  const selected = choice ? runs.find((r) => r.id === choice) : preferred;
  const runId = selected?.id;
  const query = useQuery({
    queryKey: [
      "cvd",
      organizationId,
      "measurements",
      userId,
      runId,
      selected?.status,
    ],
    enabled: !!runId,
    queryFn: async () => {
      if (!runId) throw new Error("Select a run");
      const rows = await cvdApi.getResultsForRun(runId);
      if (!Array.isArray(rows)) throw new Error("Inconsistent run association");
      return rows.map((r) => checkResult(r, organizationId, runId));
    },
    retry: 1,
    refetchInterval: (q) =>
      selected && inProgress(selected.status) && q.state.status !== "error"
        ? 5000
        : false,
  });
  return (
    <Card>
      <CardHeader>
        <CardTitle>Run measurements</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {!runs.length ? (
          <p>No runs recorded.</p>
        ) : (
          <>
            <div className="flex items-end gap-2">
              <label className="min-w-0 grow">
                <span className="text-sm font-medium">Recent run</span>
                <select
                  className="block border rounded-md p-2 w-full bg-background"
                  value={choice}
                  onChange={(e) => setChoice(e.target.value)}
                >
                  <option value="">
                    Automatic · {preferred?.id.slice(0, 8)} ·{" "}
                    {preferred?.status}
                  </option>
                  {choice && !selected && (
                    <option value={choice}>Outside the recent list</option>
                  )}
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.id.slice(0, 8)} ·{" "}
                      {r.lot_id || r.run_number || r.status} ·{" "}
                      {new Date(r.created_at).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
              <Button
                variant="outline"
                disabled={!selected || query.isFetching}
                onClick={() => void query.refetch()}
              >
                Reload
              </Button>
            </div>
            {selected && (
              <p className="text-xs text-muted-foreground break-all">
                <Link className="underline" href={"/cvd/runs/" + selected.id}>
                  {selected.id}
                </Link>{" "}
                · {selected.status} · A dash means no recorded value.
              </p>
            )}
            {!selected ? (
              <p>Choose a run from the latest 50.</p>
            ) : query.isError ? (
              <p role="alert">Results unavailable. Reload to retry.</p>
            ) : query.isLoading ? (
              <p role="status">Loading results…</p>
            ) : query.data?.length ? (
              query.data.map((r) => (
                <div key={r.id} className="space-y-3">
                  <Measurement result={r} />
                  <Link
                    className="inline-block underline text-sm"
                    href={"/cvd/results/" + r.id}
                  >
                    View result details
                  </Link>
                </div>
              ))
            ) : (
              <p>No result recorded for this run.</p>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
