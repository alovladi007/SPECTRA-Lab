"use client";

import { useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cvdApi, type SPCPoint, type SPCSeries } from "@/lib/api/cvd";
import {
  ReadFailure,
  SaveRecord,
  quantity,
  timeLabel,
  validId,
} from "./RunDetailShared";

interface SPCChartProps {
  series: SPCSeries;
  scope: string[];
  recipeId?: string;
  interval: number | false;
}

const limits = [
  ["lcl", "Lower control limit", "#be123c", "5 4"],
  ["center_line", "Center line", "#475569", ""],
  ["ucl", "Upper control limit", "#be123c", "5 4"],
  ["lsl", "Lower specification", "#a16207", "2 3"],
  ["usl", "Upper specification", "#a16207", "2 3"],
] as const;

function validPoint(p: SPCPoint, seriesId: string, recipeId?: string) {
  return (
    p.series_id === seriesId &&
    validId(p.id) &&
    Number.isFinite(p.value) &&
    Number.isFinite(Date.parse(p.timestamp)) &&
    typeof p.out_of_control === "boolean" &&
    Array.isArray(p.violation_rules) &&
    p.violation_rules.every((rule) => typeof rule === "string") &&
    (p.run_id == null ? !recipeId : validId(p.run_id))
  );
}

function Chart({ series, points }: { series: SPCSeries; points: SPCPoint[] }) {
  const flagged = points.filter((p) => p.out_of_control).length;
  const rows = points.map((p, i) => ({ ...p, position: i + 1 }));
  return (
    <>
      <p className="text-sm">
        Showing the latest {points.length}{" "}
        {points.length === 1 ? "point" : "points"} in order of observation.{" "}
        <strong>{flagged} flagged in this window.</strong>
      </p>
      <div
        className="w-full min-w-0 h-72"
        role="img"
        aria-label={
          series.metric_name +
          " by sample order. Red diamonds indicate stored flags. Values in the table below."
        }
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={rows}
            margin={{ top: 12, right: 18, left: 0, bottom: 4 }}
          >
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis dataKey="position" fontSize={11} minTickGap={18} />
            <YAxis domain={["auto", "auto"]} fontSize={11} width={62} />
            {limits.map(([key, , color, dash]) => {
              const value = series[key];
              return typeof value === "number" && Number.isFinite(value) ? (
                <ReferenceLine
                  key={key}
                  y={value}
                  stroke={color}
                  strokeDasharray={dash || undefined}
                  ifOverflow="extendDomain"
                />
              ) : null;
            })}
            <Tooltip
              content={({ active, payload }) => {
                const point: SPCPoint | undefined = payload?.[0]?.payload;
                if (!active || !point) return null;
                return (
                  <div className="rounded border bg-white p-2 shadow text-sm max-w-56 [overflow-wrap:anywhere]">
                    <p>{timeLabel(point.timestamp)}</p>
                    <p>
                      {series.metric_name} · <strong>{point.value}</strong>
                    </p>
                    {point.out_of_control && (
                      <p className="font-medium text-red-800">Flagged</p>
                    )}
                    {point.violation_rules.length > 0 && (
                      <p>{point.violation_rules.join(", ")}</p>
                    )}
                  </div>
                );
              }}
            />
            <Line
              dataKey="value"
              type="linear"
              stroke="#2563eb"
              strokeWidth={1.6}
              isAnimationActive={false}
              dot={({ cx, cy, payload }) =>
                payload.out_of_control ? (
                  <path
                    key={payload.id}
                    transform={"translate(" + cx + "," + cy + ")"}
                    d="M0,-6L6,0L0,6L-6,0Z"
                    fill="#be123c"
                    stroke="white"
                    strokeWidth={1}
                  />
                ) : (
                  <circle
                    key={payload.id}
                    cx={cx}
                    cy={cy}
                    r={points.length > 100 ? 2 : 3}
                    fill="#2563eb"
                  />
                )
              }
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="text-xs text-muted-foreground">
        Sample numbers follow the displayed order. Red diamonds mark flags
        recorded by the service. Control limits use dashed lines and
        specification limits use dotted lines.
      </p>
      <PointTable points={rows} flagged={flagged} />
    </>
  );
}

function PointTable({
  points,
  flagged,
}: {
  points: (SPCPoint & { position: number })[];
  flagged: number;
}) {
  const [onlyFlags, setOnlyFlags] = useState(false);
  const rows =
    onlyFlags && flagged ? points.filter((p) => p.out_of_control) : points;
  return (
    <details className="text-sm">
      <summary className="font-medium cursor-pointer">
        Review readings and flags
      </summary>
      {flagged > 0 && (
        <label className="my-3 flex items-center gap-2">
          <input
            type="checkbox"
            checked={onlyFlags}
            onChange={(e) => setOnlyFlags(e.target.checked)}
          />{" "}
          Show flagged rows only ({flagged})
        </label>
      )}
      <div className="max-h-72 overflow-auto">
        <table className="min-w-full text-left tabular-nums text-xs">
          <thead className="sticky top-0 bg-gray-50">
            <tr>
              <th className="p-2">Sample</th>
              <th className="p-2">Timestamp</th>
              <th className="p-2">Value</th>
              <th className="p-2">Recorded flag</th>
              <th className="p-2">Rules</th>
              <th className="p-2">Run</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((p) => (
              <tr key={p.id} className="border-t">
                <td className="p-2">{p.position}</td>
                <td className="p-2 whitespace-nowrap">{p.timestamp}</td>
                <td className="p-2">{p.value}</td>
                <td className="p-2">
                  {p.out_of_control ? (
                    <strong className="text-red-800">Flagged</strong>
                  ) : (
                    "No flag"
                  )}
                </td>
                <td className="p-2">{p.violation_rules.join(", ") || "—"}</td>
                <td className="p-2">
                  {p.run_id ? (
                    <Link
                      href={"/cvd/runs/" + p.run_id}
                      className="text-blue-700 underline"
                      title={p.run_id}
                    >
                      {p.run_id.slice(0, 8)}…
                    </Link>
                  ) : (
                    "—"
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

export default function SPCChart({
  series,
  scope,
  recipeId,
  interval,
}: SPCChartProps) {
  const [limit, setLimit] = useState(100);
  const query = useQuery({
    queryKey: [...scope, "points", series.id, limit],
    enabled: series.point_count > 0,
    queryFn: async () => {
      const rows = await cvdApi.getSPCPoints(series.id, limit, recipeId);
      if (
        !Array.isArray(rows) ||
        rows.length > limit ||
        rows.some((p) => !validPoint(p, series.id, recipeId))
      ) {
        throw Error("Invalid SPC readings");
      }
      return rows;
    },
    retry: false,
    refetchInterval: (q) => (q.state.status === "error" ? false : interval),
  });
  const points = query.isSuccess && series.point_count > 0 ? query.data : [];
  return (
    <Card className="min-w-0">
      <CardHeader className="space-y-3">
        <div className="space-y-1 min-w-0 [overflow-wrap:anywhere]">
          <CardTitle>{series.name || series.metric_name}</CardTitle>
          <CardDescription>
            {series.metric_name} · Individual observations
          </CardDescription>
          {series.instrument_id && (
            <p className="text-xs text-muted-foreground">
              Instrument {series.instrument_id}
            </p>
          )}
        </div>
        <p className="text-sm tabular-nums">
          Matching points {series.point_count} · Flagged{" "}
          {series.violation_count}
        </p>
        <dl className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-sm">
          {limits.map(([key, label, color]) => (
            <div key={key}>
              <dt className="text-xs" style={{ color }}>
                {label}
              </dt>
              <dd className="font-semibold tabular-nums [overflow-wrap:anywhere]">
                {quantity(series[key])}
              </dd>
            </div>
          ))}
          {!recipeId && series.point_count > 0 && (
            <div>
              <dt className="text-xs text-slate-600">Stored Cp / Cpk</dt>
              <dd className="font-semibold tabular-nums [overflow-wrap:anywhere]">
                {quantity(series.cp)} / {quantity(series.cpk)}
              </dd>
            </div>
          )}
        </dl>
      </CardHeader>
      <CardContent className="space-y-4">
        {series.point_count === 0 ? (
          <p className="text-sm text-muted-foreground">
            No observations recorded for this series.
          </p>
        ) : (
          <>
            <div className="flex flex-wrap justify-between items-center gap-2">
              <label className="flex items-center gap-2 text-sm font-medium">
                Recent points
                <select
                  className="rounded border bg-white px-2 py-1"
                  value={limit}
                  onChange={(e) => setLimit(Number(e.target.value))}
                >
                  {[25, 100, 250].map((n) => (
                    <option value={n} key={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
              {points.length > 0 && (
                <SaveRecord
                  name={"cvd-spc-" + series.id}
                  data={{
                    series,
                    cvd_recipe_id: recipeId ?? null,
                    limit,
                    points,
                  }}
                >
                  Export points JSON
                </SaveRecord>
              )}
            </div>
            {query.isPending ? (
              <p role="status">Loading SPC observations…</p>
            ) : query.isError ? (
              <ReadFailure
                title="SPC observations could not be loaded."
                retry={() => void query.refetch()}
              />
            ) : points.length ? (
              <Chart series={series} points={points} />
            ) : (
              <p className="text-sm text-muted-foreground">
                No matching observations returned. Refresh SPC to update the
                counts.
              </p>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
