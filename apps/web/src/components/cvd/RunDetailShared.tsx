"use client";

import { useEffect, useState, type ReactNode } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Download, RefreshCw } from "lucide-react";
import { useAuthStore } from "@/stores";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cvdApi, type CVDResult, type CVDRun } from "@/lib/api/cvd";

export type Scope = { org: string; key: string[] };
export const runStates = [
  "running",
  "queued",
  "paused",
  "succeeded",
  "failed",
  "aborted",
  "blocked",
];
export const inProgress = (state: string) =>
  ["running", "queued", "paused"].includes(state);
export const validId = (id: unknown): id is string =>
  typeof id === "string" &&
  /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(id);

export function RunAccess({
  children,
  recordId,
}: {
  children: (scope: Scope) => ReactNode;
  recordId?: string;
}) {
  const [mounted, setMounted] = useState(false);
  const user = useAuthStore((s) => s.user);
  const loading = useAuthStore((s) => s.loading);
  const signedIn = useAuthStore((s) => s.isAuthenticated);
  useEffect(() => setMounted(true), []);
  if (!mounted || loading)
    return (
      <p role="status" className="p-6">
        Checking access…
      </p>
    );
  if (!signedIn || !user?.organization_id)
    return (
      <main className="p-6">
        <Link href="/login" className="underline">
          Sign in
        </Link>{" "}
        to view your organization’s CVD records.
      </main>
    );
  if (recordId !== undefined && !validId(recordId))
    return (
      <main className="p-6 space-y-3">
        <p role="alert">This record link has an invalid identifier.</p>
        <Link href="/cvd/runs" className="underline">
          Back to runs
        </Link>
      </main>
    );
  const org = user.organization_id;
  return (
    <main
      key={[org, user.id, recordId].join("/")}
      className="container mx-auto min-w-0 space-y-6 bg-slate-50 p-4 text-slate-900 [--muted-foreground:71,85,105] sm:p-6"
    >
      {children({ org, key: ["cvd", org, "history", user.id] })}
    </main>
  );
}

export function checkRun(row: CVDRun, org: string, id?: string) {
  if (
    !row ||
    !validId(row.id) ||
    (id && row.id !== id) ||
    row.org_id !== org ||
    !Array.isArray(row.wafer_ids) ||
    row.wafer_ids.some((name) => typeof name !== "string") ||
    typeof row.status !== "string" ||
    (row.recipe &&
      (row.recipe.org_id !== org || row.recipe.id !== row.cvd_recipe_id)) ||
    (row.recipe?.process_mode &&
      (row.recipe.process_mode.org_id !== org ||
        row.recipe.process_mode.id !== row.recipe.process_mode_id)) ||
    (row.process_mode &&
      (row.process_mode.org_id !== org ||
        row.process_mode.id !== row.process_mode_id))
  )
    throw Error("Invalid run association");
  return row;
}

export function checkResult(result: CVDResult, org: string, runId?: string) {
  if (
    !result ||
    !validId(result.id) ||
    !validId(result.run_id) ||
    (runId && result.run_id !== runId)
  )
    throw Error("Invalid result association");
  if (result.run) checkRun(result.run, org, result.run_id);
  return result;
}

export function useRegisteredTools(scope: Scope) {
  return useQuery({
    queryKey: [...scope.key, "instruments"],
    queryFn: async () => {
      const rows = await cvdApi.getInstruments();
      if (!Array.isArray(rows)) throw Error("Instrument list unavailable");
      return new Map(rows.map((r) => [r.id, r.name]));
    },
    retry: false,
  });
}

export function timeLabel(value?: string | null) {
  if (!value) return "—";
  const d = new Date(value);
  return Number.isFinite(d.getTime()) ? d.toLocaleString() : "—";
}

export function quantity(value: unknown, unit = "") {
  return typeof value === "number" && Number.isFinite(value)
    ? String(value) + unit
    : "—";
}

export function Status({ state }: { state: string }) {
  const variant =
    state === "succeeded"
      ? "success"
      : state === "failed" || state === "aborted"
        ? "destructive"
        : state === "blocked" || state === "paused"
          ? "warning"
          : state === "running"
            ? "default"
            : "secondary";
  return (
    <Badge variant={variant} className="capitalize">
      {state || "Unknown"}
    </Badge>
  );
}

export function ReadFailure({
  title,
  retry,
}: {
  title: string;
  retry: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center gap-3 rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950"
    >
      <p>{title} Check your access or try again.</p>
      <Button type="button" variant="outline" size="sm" onClick={retry}>
        <RefreshCw size={14} className="mr-2" />
        Retry
      </Button>
    </div>
  );
}

export function SaveRecord({
  name,
  data,
  children,
}: {
  name: string;
  data: unknown;
  children: ReactNode;
}) {
  function save() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    link.download = name + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  }
  return (
    <Button type="button" variant="outline" size="sm" onClick={save}>
      <Download size={15} className="mr-2" />
      {children}
    </Button>
  );
}

export function Fields({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-1 gap-x-4 gap-y-5 min-[360px]:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
      {items.map(([label, value]) => (
        <div key={label} className="min-w-0">
          <dt className="text-xs text-muted-foreground">{label}</dt>
          <dd className="mt-1 font-medium tabular-nums [overflow-wrap:anywhere]">
            {value ?? "—"}
          </dd>
        </div>
      ))}
    </dl>
  );
}
