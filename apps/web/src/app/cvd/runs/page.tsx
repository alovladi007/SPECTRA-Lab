"use client";

import { Fragment, useState } from "react";
import Link from "next/link";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  Search,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cvdApi } from "@/lib/api/cvd";
import { RunDetailMeasurements } from "@/components/cvd/RunDetailMeasurements";
import {
  RunAccess,
  ReadFailure,
  SaveRecord,
  Status,
  checkRun,
  quantity,
  runStates,
  timeLabel,
  useRegisteredTools,
  type Scope,
} from "@/components/cvd/RunDetailShared";

const pageSize = 25;
export default function CVDRunsPage() {
  return <RunAccess>{(scope) => <History scope={scope} />}</RunAccess>;
}

function History({ scope }: { scope: Scope }) {
  const client = useQueryClient();
  const [page, setPage] = useState(0);
  const [status, setStatus] = useState("");
  const [search, setSearch] = useState("");
  const [expanded, expand] = useState("");
  const tools = useRegisteredTools(scope);
  const query = useQuery({
    queryKey: [...scope.key, "runs", status, page],
    queryFn: async () => {
      const rows = await cvdApi.getRuns({
        ...(status ? { status } : {}),
        skip: page * pageSize,
        limit: pageSize + 1,
        sort_by: "created_at",
        sort_desc: true,
      });
      if (!Array.isArray(rows)) throw Error("Invalid run list");
      return rows.map((row) => checkRun(row, scope.org));
    },
    retry: false,
    refetchInterval: (q) =>
      page === 0 && q.state.status !== "error" ? 5000 : false,
  });
  const rows = query.isError ? [] : (query.data ?? []).slice(0, pageSize);
  const instruments = tools.isError ? undefined : tools.data;
  const text = search.trim().toLowerCase();
  const filtered = rows.filter(
    (r) =>
      !text ||
      [
        r.id,
        r.run_number,
        r.lot_id,
        r.recipe?.name,
        r.cvd_recipe_id,
        r.instrument_id,
        instruments?.get(r.instrument_id),
        r.process_mode?.name,
        r.recipe?.film_target,
        ...r.wafer_ids,
      ].some((v) => v?.toLowerCase().includes(text)),
  );
  function navigate(p: number) {
    expand("");
    setPage(p);
  }
  function refresh() {
    void query.refetch();
    void tools.refetch();
    if (expanded)
      void client.invalidateQueries({
        queryKey: [...scope.key, "run-results", expanded],
      });
  }

  return (
    <>
      <Link
        href="/cvd"
        className="inline-flex items-center gap-2 text-sm text-blue-700 hover:underline"
      >
        <ArrowLeft size={15} />
        CVD overview
      </Link>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold">CVD runs</h1>
          <p className="mt-1 text-muted-foreground">
            Review run status, recorded conditions and film measurements.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={refresh}
            disabled={query.isFetching}
          >
            <RefreshCw size={15} className="mr-2" />
            Refresh
          </Button>
          <Button asChild size="sm">
            <Link href="/cvd/workspace">Open workspace</Link>
          </Button>
        </div>
      </div>
      <Card className="min-w-0">
        <CardHeader>
          <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_13rem]">
            <label className="grid gap-2 text-sm font-medium">
              Filter this page
              <span className="relative">
                <Search
                  className="absolute left-3 top-3 h-4 w-4 text-gray-500"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  className="min-h-10 w-full rounded-md border bg-white py-2 pl-9 pr-2 font-normal"
                  placeholder="Run, recipe, tool, lot or wafer"
                  value={search}
                  onChange={(event) => {
                    setSearch(event.target.value);
                    expand("");
                  }}
                />
              </span>
            </label>
            <label className="grid gap-2 text-sm font-medium">
              Run status
              <select
                className="min-h-10 rounded-md border bg-white px-3 font-normal"
                value={status}
                onChange={(event) => {
                  setStatus(event.target.value);
                  navigate(0);
                }}
              >
                <option value="">All statuses</option>
                {runStates.map((s) => (
                  <option key={s} value={s}>
                    {s[0].toUpperCase() + s.slice(1)}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <CardTitle>
                Page {page + 1}
                {query.isSuccess
                  ? " · " + filtered.length + " of " + rows.length + " shown"
                  : ""}
              </CardTitle>
              <CardDescription>
                Newest first.{" "}
                {page === 0
                  ? "This page refreshes every five seconds."
                  : "Use Refresh to check for updates."}
              </CardDescription>
            </div>
            {!!filtered.length && (
              <SaveRecord name={"cvd-runs-page-" + (page + 1)} data={filtered}>
                Export shown runs
              </SaveRecord>
            )}
          </div>
          {tools.isError && (
            <p role="alert" className="text-sm text-amber-800">
              Instrument names could not be loaded. Tool IDs remain available.
            </p>
          )}
          {query.isPending ? (
            <p role="status">Loading runs…</p>
          ) : query.isError ? (
            <ReadFailure title="Runs could not be loaded." retry={refresh} />
          ) : !filtered.length ? (
            <p
              role="status"
              className="rounded border p-6 text-center text-sm text-muted-foreground"
            >
              {rows.length
                ? "No run on this page matches the search."
                : page
                  ? "No further runs on this page."
                  : status
                    ? "No runs with this status."
                    : "No runs have been recorded."}
            </p>
          ) : (
            <Table aria-label="CVD runs">
              <TableHeader>
                <TableRow>
                  <TableHead>Run</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Results</TableHead>
                  <TableHead>Recipe</TableHead>
                  <TableHead>Tool</TableHead>
                  <TableHead>Lot</TableHead>
                  <TableHead>Wafers</TableHead>
                  <TableHead>Started</TableHead>
                  <TableHead>Duration</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {filtered.map((r) => {
                  const selected = expanded === r.id;
                  const label = r.run_number || r.id;
                  return (
                    <Fragment key={r.id}>
                      <TableRow>
                        <TableCell className="min-w-32">
                          <Link
                            href={"/cvd/runs/" + r.id}
                            className="font-medium text-blue-700 underline [overflow-wrap:anywhere]"
                          >
                            {label}
                          </Link>
                        </TableCell>
                        <TableCell>
                          <Status state={r.status} />
                        </TableCell>
                        <TableCell>
                          <button
                            type="button"
                            aria-expanded={selected}
                            aria-label={
                              (selected ? "Hide" : "Show") +
                              " measurements for " +
                              label
                            }
                            onClick={() => expand(selected ? "" : r.id)}
                            className="font-medium text-blue-700 underline"
                          >
                            {selected ? "Hide" : "Inspect"}
                          </button>
                        </TableCell>
                        <TableCell className="min-w-32 [overflow-wrap:anywhere]">
                          {r.recipe?.name || r.cvd_recipe_id}
                        </TableCell>
                        <TableCell className="min-w-32 [overflow-wrap:anywhere]">
                          {instruments?.get(r.instrument_id) || r.instrument_id}
                        </TableCell>
                        <TableCell className="max-w-40 [overflow-wrap:anywhere]">
                          {r.lot_id || "—"}
                        </TableCell>
                        <TableCell>{r.wafer_ids.length}</TableCell>
                        <TableCell className="min-w-32">
                          {timeLabel(r.start_time)}
                        </TableCell>
                        <TableCell className="whitespace-nowrap">
                          {quantity(r.duration_seconds, " s")}
                        </TableCell>
                      </TableRow>
                      {selected && (
                        <TableRow>
                          <TableCell colSpan={9}>
                            <RunDetailMeasurements run={r} scope={scope} />
                          </TableCell>
                        </TableRow>
                      )}
                    </Fragment>
                  );
                })}
              </TableBody>
            </Table>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={!page || query.isPending}
              onClick={() => navigate(page - 1)}
            >
              <ChevronLeft size={16} />
              Previous
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={!query.isSuccess || query.data.length <= pageSize}
              onClick={() => navigate(page + 1)}
            >
              Next
              <ChevronRight size={16} />
            </Button>
          </div>
        </CardContent>
      </Card>
    </>
  );
}
