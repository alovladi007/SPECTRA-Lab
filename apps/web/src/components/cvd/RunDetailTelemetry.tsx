"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cvdApi, type CVDTelemetry, type CVDRun } from "@/lib/api/cvd";
import {
  Fields,
  ReadFailure,
  SaveRecord,
  inProgress,
  quantity,
  type Scope,
} from "./RunDetailShared";

const chunk = 250;
const scalarSignals = [
  ["chamber_pressure_torr", "Chamber pressure", "Torr"],
  ["deposition_rate_nm_per_min", "Deposition rate", "nm/min"],
  ["rf_power_w", "RF power", "W"],
  ["rf_reflected_w", "Reflected RF power", "W"],
  ["dc_bias_v", "DC bias", "V"],
  ["qcm_thickness_nm", "QCM thickness", "nm"],
  ["qcm_rate_nm_per_s", "QCM deposition rate", "nm/s"],
  ["ellipsometer_thickness_nm", "Ellipsometer thickness", "nm"],
  ["reflectometer_thickness_nm", "Reflectometer thickness", "nm"],
  ["plasma_impedance_ohm", "Plasma impedance", "Ω"],
  ["microwave_power_w", "Microwave power", "W"],
  ["filament_temp_c", "Filament temperature", "°C"],
  ["filament_current_a", "Filament current", "A"],
  ["laser_power_w", "Laser power", "W"],
  ["laser_energy_mj", "Laser energy", "mJ"],
  ["plasma_density_proxy", "Plasma density proxy", ""],
] as const;
type Reading = CVDTelemetry &
  Partial<Record<(typeof scalarSignals)[number][0], number | null>>;
type Signal = {
  id: string;
  label: string;
  unit: string;
  read: (point: Reading) => unknown;
};

function channels(rows: Reading[]) {
  const list: Signal[] = scalarSignals.map(([id, label, unit]) => ({
    id,
    label,
    unit,
    read: (row) => row[id],
  }));
  for (const [key, name, unit] of [
    ["temperature_zones_c", "Temperature", "°C"],
    ["gas_flows_sccm", "Gas flow", "sccm"],
  ] as const) {
    const names = new Set(rows.flatMap((row) => Object.keys(row[key] ?? {})));
    for (const k of [...names].sort()) {
      list.push({
        id: key + "/" + k,
        label: name + " · " + k,
        unit,
        read: (row) => row[key]?.[k],
      });
    }
  }
  return list.filter((s) => rows.some((r) => Number.isFinite(s.read(r))));
}

function Trace({
  rows,
  choice,
  setChoice,
}: {
  rows: Reading[];
  choice: string;
  setChoice: (value: string) => void;
}) {
  const signals = channels(rows);
  const channel = choice ? signals.find((s) => s.id === choice) : signals[0];
  if (!signals.length)
    return (
      <p className="text-sm text-muted-foreground">
        No numeric channels were recorded on this page.
      </p>
    );
  const select = (
    <label className="grid gap-1 text-sm font-medium">
      Recorded channel
      <select
        className="min-w-0 w-full sm:max-w-md p-2 rounded border bg-white"
        value={channel?.id ?? choice}
        onChange={(e) => setChoice(e.target.value)}
      >
        {!channel && (
          <option value={choice}>Selected channel unavailable</option>
        )}
        {signals.map((s) => (
          <option key={s.id} value={s.id}>
            {s.label}
            {s.unit ? " (" + s.unit + ")" : ""}
          </option>
        ))}
      </select>
    </label>
  );
  if (!channel)
    return (
      <>
        {select}
        <p role="status" className="text-sm text-muted-foreground">
          There are no readings for this channel on this page. Choose another
          channel or page.
        </p>
      </>
    );
  const data = rows.map((row) => {
    const value = channel.read(row);
    return {
      id: row.id,
      ts: row.ts,
      time: Date.parse(row.ts),
      value: typeof value === "number" && Number.isFinite(value) ? value : null,
    };
  });
  const values = data.flatMap((d) => (d.value === null ? [] : [d.value]));
  const unit = channel.unit ? " " + channel.unit : "";
  return (
    <div className="space-y-4 min-w-0">
      {select}
      <Fields
        items={[
          ["Valid readings", values.length + " of " + data.length],
          ["Minimum", quantity(Math.min(...values), unit)],
          ["Maximum", quantity(Math.max(...values), unit)],
          ["Last recorded on page", quantity(values.at(-1), unit)],
        ]}
      />
      <div
        className="h-64 w-full min-w-0"
        role="img"
        aria-label={
          channel.label +
          " by time, " +
          values.length +
          " readings. Table below."
        }
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={data}
            margin={{ top: 10, bottom: 10, left: 0, right: 22 }}
          >
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis
              dataKey="time"
              type="number"
              domain={["dataMin", "dataMax"]}
              tickFormatter={(n) => new Date(n).toLocaleTimeString()}
              minTickGap={30}
              fontSize={11}
            />
            <YAxis domain={["auto", "auto"]} fontSize={11} width={64} />
            <Tooltip
              labelFormatter={(n) => new Date(Number(n)).toLocaleString()}
            />
            <Line
              dataKey="value"
              name={channel.label}
              unit={unit}
              type="linear"
              stroke="#2563eb"
              strokeWidth={1.8}
              isAnimationActive={false}
              connectNulls={false}
              dot={{ r: 2, fill: "#2563eb", strokeWidth: 0 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary className="cursor-pointer text-sm font-medium">
          View sample times and readings
        </summary>
        <div className="mt-2 max-h-64 overflow-auto">
          <table className="text-left w-full text-sm tabular-nums">
            <thead className="sticky top-0 bg-gray-50">
              <tr>
                <th className="p-2">Timestamp</th>
                <th className="p-2">
                  {channel.label}
                  {unit}
                </th>
              </tr>
            </thead>
            <tbody>
              {data.map((d) => (
                <tr key={d.id} className="border-b">
                  <td className="p-2">{d.ts}</td>
                  <td className="p-2">{quantity(d.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

export function RunDetailTelemetry({
  run,
  scope,
}: {
  run: CVDRun;
  scope: Scope;
}) {
  const [page, setPage] = useState(0);
  const [choice, setChoice] = useState("");

  const query = useQuery({
    queryKey: [...scope.key, "telemetry", run.id, run.status, page],
    queryFn: async () => {
      const rows = await cvdApi.getTelemetryForRun(run.id, {
        skip: page * chunk,
        limit: chunk + 1,
      });
      if (
        !Array.isArray(rows) ||
        rows.some(
          (r) => r.cvd_run_id !== run.id || !Number.isFinite(Date.parse(r.ts)),
        )
      )
        throw Error("Invalid telemetry record");
      return rows;
    },
    retry: false,
    refetchInterval: (q) =>
      inProgress(run.status) &&
      q.state.status !== "error" &&
      (q.state.data?.length ?? 0) <= chunk
        ? 5000
        : false,
  });
  const rows = query.isSuccess ? query.data.slice(0, chunk) : [];
  return (
    <Card className="min-w-0">
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <CardTitle>Recorded telemetry</CardTitle>
          {rows.length > 0 && (
            <SaveRecord
              name={"cvd-telemetry-" + run.id + "-page-" + (page + 1)}
              data={rows}
            >
              Export page JSON
            </SaveRecord>
          )}
        </div>
        <CardDescription>
          Oldest samples first. Charts use local time. The table preserves the
          recorded timestamps.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {query.isPending ? (
          <p role="status">Loading telemetry…</p>
        ) : query.isError ? (
          <ReadFailure
            title="Telemetry could not be loaded."
            retry={() => void query.refetch()}
          />
        ) : rows.length ? (
          <Trace rows={rows} choice={choice} setChoice={setChoice} />
        ) : (
          <p className="text-muted-foreground text-sm">
            {page
              ? "No further samples on this page."
              : "No telemetry has been recorded for this run."}
          </p>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm text-muted-foreground">
            Page {page + 1}
            {rows.length ? " · " + rows.length + " samples" : ""}
          </span>
          <div className="flex gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={!page || query.isPending}
              onClick={() => setPage(page - 1)}
            >
              Previous
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={!query.isSuccess || query.data.length <= chunk}
              onClick={() => setPage(page + 1)}
            >
              Next
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
