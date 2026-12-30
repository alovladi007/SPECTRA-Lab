"use client";

import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  CardDescription,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import Link from "next/link";
import { useAuthStore } from "@/stores";
import { cvdApi, type CVDOverviewRow } from "@/lib/api/cvd";

const metrics = {
  thickness: "Mean thickness (nm)",
  stress: "Stress (MPa)",
  uniformity: "Uniformity (%)",
  adhesion: "Adhesion score",
};
type Metric = keyof typeof metrics;
const provenance = {
  submitted: "Submitted",
  simulated: "Simulated",
  unspecified: "Origin unspecified",
};
const format = new Intl.NumberFormat(undefined, {
  maximumSignificantDigits: 5,
});
const show = (x: number | null) => (x == null ? "—" : format.format(x));
const time = (instant: number) => new Date(instant).toLocaleString();
const cohort = (r: CVDOverviewRow) =>
  JSON.stringify([r.source, r.cvd_recipe_id, r.film_material]);

function Trends({
  rows,
  tools,
}: {
  rows: CVDOverviewRow[];
  tools: Map<string, string>;
}) {
  const [metric, chooseMetric] = useState<Metric>("thickness");
  const [group, chooseGroup] = useState("");
  const [instrument, chooseInstrument] = useState("");
  const results = rows.filter(
    (row) => row.result_id && row.source && row.recorded_at,
  );
  const groups = new Map(results.map((r) => [cohort(r), r]));
  // Do not silently change cohorts while a user is inspecting a trend.
  const first = results.length ? cohort(results[0]) : "";
  useEffect(() => {
    if (!group && first) chooseGroup(first);
  }, [group, first]);
  const key = group || first;
  const subset = results.filter((r) => cohort(r) === key);
  const ids = Array.from(new Set(subset.map((r) => r.instrument_id)));
  const points = subset
    .filter((r) => !instrument || r.instrument_id === instrument)
    .map((r) => ({ ...r, t: Date.parse(r.recorded_at!), value: r[metric] }))
    .sort((a, b) => a.t - b.t);
  const values = points.flatMap((p) => (p.value == null ? [] : [p.value]));
  const stats = ids
    .filter((id) => !instrument || instrument === id)
    .map((id) => {
      const list = points
        .filter((p) => p.instrument_id === id)
        .flatMap((p) => (p.value == null ? [] : [p.value]));
      return {
        id,
        n: list.length,
        mean: list.length
          ? list.reduce((a, b) => a + b, 0) / list.length
          : null,
        min: list.length ? Math.min(...list) : null,
        max: list.length ? Math.max(...list) : null,
      };
    });
  return (
    <Card>
      <CardHeader>
        <CardTitle>Film measurements</CardTitle>
        <CardDescription>
          Compare results from one recipe, film and source at a time. The time
          axis uses result creation time. A dash means no reading was recorded.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {!results.length ? (
          <p>No film results recorded in this selection.</p>
        ) : (
          <>
            <div className="grid gap-3 md:grid-cols-3 text-sm">
              <label className="min-w-0">
                Source, recipe and film
                <select
                  className="block mt-1 border p-2 bg-background w-full rounded-md"
                  value={key}
                  onChange={(e) => {
                    chooseGroup(e.target.value);
                    chooseInstrument("");
                  }}
                >
                  {group && !groups.has(group) && (
                    <option value={group}>Outside the latest 100 runs</option>
                  )}
                  {Array.from(groups, ([k, r]) => (
                    <option key={k} value={k}>
                      {provenance[r.source!]} · {r.recipe || "Recipe"} (
                      {r.cvd_recipe_id.slice(0, 8)}) · {r.film_material}
                    </option>
                  ))}
                </select>
              </label>
              <label className="min-w-0">
                Instrument
                <select
                  className="block mt-1 border p-2 bg-background w-full rounded-md"
                  value={instrument}
                  onChange={(e) => chooseInstrument(e.target.value)}
                >
                  <option value="">All instruments</option>
                  {instrument && !ids.includes(instrument) && (
                    <option value={instrument}>Outside the selection</option>
                  )}
                  {ids.map((id) => (
                    <option key={id} value={id}>
                      {tools.get(id) || id}
                    </option>
                  ))}
                </select>
              </label>
              <label className="min-w-0">
                Measurement
                <select
                  className="block mt-1 border p-2 bg-background w-full rounded-md"
                  value={metric}
                  onChange={(e) => chooseMetric(e.target.value as Metric)}
                >
                  {Object.entries(metrics).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <p className="font-semibold">
              {metrics[metric]} · {values.length}{" "}
              {values.length === 1 ? "reading" : "readings"} across{" "}
              {points.length} {points.length === 1 ? "result" : "results"}
            </p>
            {!values.length ? (
              <p>There are no recorded values for this selection.</p>
            ) : (
              <>
                <div className="w-full min-w-0 h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={points}>
                      <CartesianGrid strokeDasharray="4 4" vertical={false} />
                      <XAxis
                        type="number"
                        dataKey="t"
                        domain={["dataMin", "dataMax"]}
                        tickFormatter={time}
                        minTickGap={60}
                        fontSize={11}
                      />
                      <YAxis
                        domain={["auto", "auto"]}
                        tickFormatter={show}
                        width={70}
                        fontSize={11}
                      />
                      <Tooltip
                        labelFormatter={(v) => time(Number(v))}
                        contentStyle={{ color: "#172537" }}
                      />
                      <Line
                        type="linear"
                        dataKey="value"
                        name={metrics[metric]}
                        isAnimationActive={false}
                        stroke="#0d9488"
                        strokeWidth={instrument || ids.length === 1 ? 2 : 0}
                        dot={{ r: 4, fill: "#0d9488" }}
                        connectNulls={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div className="overflow-auto">
                  <table className="text-sm w-full text-right tabular-nums">
                    <thead>
                      <tr>
                        <th className="text-left">Instrument</th>
                        <th>Readings</th>
                        <th>Mean</th>
                        <th>Minimum</th>
                        <th>Maximum</th>
                      </tr>
                    </thead>
                    <tbody>
                      {stats.map((s) => (
                        <tr className="border-t" key={s.id}>
                          <td className="text-left py-2">
                            {tools.get(s.id) || s.id}
                          </td>
                          <td>{s.n}</td>
                          <td>{show(s.mean)}</td>
                          <td>{show(s.min)}</td>
                          <td>{show(s.max)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            <details>
              <summary className="cursor-pointer">
                Recorded values by run
              </summary>
              <div className="overflow-auto max-h-80">
                <table className="text-left w-full text-sm tabular-nums">
                  <thead>
                    <tr>
                      <th>Recorded</th>
                      <th>Instrument</th>
                      <th>Run</th>
                      <th>{metrics[metric]}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {points.map((p) => (
                      <tr key={p.run_id} className="border-t">
                        <td className="py-2">{time(p.t)}</td>
                        <td>{tools.get(p.instrument_id) || p.instrument_id}</td>
                        <td>
                          <Link
                            className="underline"
                            href={`/cvd/results/${p.result_id}`}
                          >
                            {p.run_id.slice(0, 8)}
                          </Link>
                        </td>
                        <td>{show(p.value)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </>
        )}
      </CardContent>
    </Card>
  );
}

function Overview({
  organization,
  userId,
}: {
  organization: string;
  userId: string;
}) {
  const query = useQuery({
    queryKey: ["cvd", organization, "overview", userId],
    queryFn: () => cvdApi.getOverview(),
    refetchInterval: 30000,
    retry: 1,
  });
  const registry = useQuery({
    queryKey: ["cvd", organization, "instruments", userId],
    queryFn: () => cvdApi.getInstruments(),
    retry: 1,
  });
  const tools = new Map(
    (registry.isError ? [] : registry.data)?.map((r) => [r.id, r.name]),
  );
  const runs = query.isError ? undefined : query.data;
  const failed = runs?.filter((r) =>
    ["failed", "aborted", "blocked"].includes(r.status),
  );
  const counts = [
    ["Runs loaded", runs?.length],
    ["Running", runs?.filter((r) => r.status === "running").length],
    ["Succeeded", runs?.filter((r) => r.status === "succeeded").length],
    ["Results recorded", runs?.filter((r) => r.result_id).length],
  ] as const;
  return (
    <main className="container mx-auto p-4 md:p-6 space-y-6 bg-slate-50 text-slate-900 [--muted-foreground:71,85,105]">
      <div className="flex flex-wrap justify-between items-center gap-4">
        <div>
          <h1 className="text-3xl font-bold">CVD Overview</h1>
          <p className="text-muted-foreground text-sm mt-1">
            Your organization’s latest 100 runs · refreshed every 30 seconds
          </p>
        </div>
        <nav
          aria-label="CVD"
          className="flex gap-3 items-center text-sm flex-wrap"
        >
          <Link href="/cvd/recipes" className="underline">
            Recipes
          </Link>
          <Link href="/cvd/runs" className="underline">
            Runs
          </Link>
          <Link href="/cvd/workspace" className="underline">
            Workspace
          </Link>
          <Button
            variant="outline"
            disabled={query.isFetching}
            onClick={() => {
              void query.refetch();
              void registry.refetch();
            }}
          >
            Refresh
          </Button>
        </nav>
      </div>
      {query.isError ? (
        <p role="alert">CVD records unavailable. Refresh to retry.</p>
      ) : !runs ? (
        <p role="status">Loading runs…</p>
      ) : (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {counts.map(([name, n]) => (
              <Card key={name}>
                <CardHeader className="pb-2">
                  <CardDescription>{name}</CardDescription>
                </CardHeader>
                <CardContent className="text-2xl font-semibold">
                  {n}
                </CardContent>
              </Card>
            ))}
          </div>
          {registry.isError && (
            <p role="status">
              Instrument names unavailable. The table shows registered IDs.
            </p>
          )}
          <Trends rows={runs} tools={tools} />
          <Card>
            <CardHeader>
              <CardTitle>Failed, blocked or aborted runs</CardTitle>
            </CardHeader>
            <CardContent>
              {failed?.length ? (
                <ul className="divide-y">
                  {failed.map((r) => (
                    <li
                      key={r.run_id}
                      className="flex flex-wrap gap-3 py-3 text-sm"
                    >
                      <Link
                        className="underline"
                        href={`/cvd/runs/${r.run_id}`}
                      >
                        {r.run_id.slice(0, 8)}
                      </Link>
                      <span>{r.status}</span>
                      <span>{r.recipe ?? r.cvd_recipe_id}</span>
                      <span>{new Date(r.created_at).toLocaleString()}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p>
                  {runs.length
                    ? "None among the loaded runs."
                    : "No runs recorded."}
                </p>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </main>
  );
}

export default function CVDOverviewPage() {
  const user = useAuthStore((s) => s.user);
  const org = user?.organization_id;
  const loading = useAuthStore((s) => s.loading);
  if (loading) return null;
  return org ? (
    <Overview organization={org} userId={user.id} key={org + "/" + user.id} />
  ) : (
    <main className="p-6">
      <Link href="/login" className="underline">
        Sign in
      </Link>{" "}
      to view CVD records.
    </main>
  );
}
