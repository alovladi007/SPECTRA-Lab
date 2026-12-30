"use client";

import { useState } from "react";
import {
  useInfiniteQuery,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { useAuthStore } from "@/stores";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cvdApi, type SPCSeries } from "@/lib/api/cvd";
import { Fields, ReadFailure, SaveRecord, validId } from "./RunDetailShared";
import SPCChart from "./SPCChart";

interface SPCDashboardProps {
  organizationId: string;
  recipeId?: string;
  processModId?: string;
  autoRefresh?: boolean;
  refreshInterval?: number; // seconds
}

const recipePage = 100;
const chartsPerPage = 4;
const categories = [
  { label: "Thickness", match: /thickness/i },
  {
    label: "Process parameters",
    match: /temperature|pressure|flow|deposition_rate|power/i,
  },
  { label: "Quality", match: /index|stress|defect|uniformity|adhesion/i },
];

export default function SPCDashboard(props: SPCDashboardProps) {
  const user = useAuthStore((s) => s.user);
  const loading = useAuthStore((s) => s.loading);
  const signedIn = useAuthStore((s) => s.isAuthenticated);
  if (loading) return <p role="status">Checking access…</p>;
  if (
    !signedIn ||
    !user ||
    !props.organizationId ||
    user.organization_id !== props.organizationId
  ) {
    return (
      <p role="alert">Sign in to the selected organization to view SPC data.</p>
    );
  }
  // Mode changes also reset the recipe, metric, chart page and point windows.
  return (
    <ScopedDashboard
      key={[
        user.id,
        props.organizationId,
        props.processModId,
        props.recipeId,
      ].join("/")}
      {...props}
      userId={user.id}
    />
  );
}

function ScopedDashboard({
  organizationId,
  userId,
  recipeId,
  processModId,
  autoRefresh = true,
  refreshInterval = 30,
}: SPCDashboardProps & { userId: string }) {
  const [choice, setChoice] = useState("");
  const [filter, setFilter] = useState("");
  const [page, setPage] = useState(0);
  const client = useQueryClient();
  const recipe = recipeId || choice || undefined;
  const interval =
    autoRefresh && Number.isFinite(refreshInterval) && refreshInterval > 0
      ? refreshInterval * 1000
      : false;
  const modeKey = ["cvd", organizationId, "spc", userId, processModId || ""];
  const scope = [...modeKey, "series", recipe || ""];
  const recipes = useInfiniteQuery({
    queryKey: [...modeKey, "recipe-options"],
    enabled: !recipeId,
    initialPageParam: 0,
    queryFn: async ({ pageParam }) => {
      const rows = await cvdApi.getRecipes({
        ...(processModId ? { process_mode_id: processModId } : {}),
        skip: pageParam,
        limit: recipePage + 1,
      });
      if (
        !Array.isArray(rows) ||
        rows.some(
          (r) =>
            !validId(r.id) ||
            r.org_id !== organizationId ||
            (processModId && r.process_mode_id !== processModId),
        )
      ) {
        throw Error("Invalid recipe list");
      }
      return rows;
    },
    getNextPageParam: (rows, _pages, skip) =>
      rows.length > recipePage ? skip + recipePage : undefined,
    retry: false,
  });
  const options =
    recipes.data?.pages.flatMap((rows) => rows.slice(0, recipePage)) ?? [];
  const series = useQuery({
    queryKey: scope,
    queryFn: async () => {
      const rows = await cvdApi.getSPCSeries({
        ...(processModId ? { process_mode_id: processModId } : {}),
        ...(recipe ? { cvd_recipe_id: recipe } : {}),
      });
      if (
        !Array.isArray(rows) ||
        rows.some(
          (s) =>
            !validId(s.id) ||
            s.org_id !== organizationId ||
            (processModId && s.process_mode_id !== processModId) ||
            s.chart_type !== "individual" ||
            typeof s.metric_name !== "string" ||
            !Number.isSafeInteger(s.point_count) ||
            !Number.isSafeInteger(s.violation_count) ||
            s.violation_count < 0 ||
            s.violation_count > s.point_count,
        )
      )
        throw Error("Invalid SPC series");
      // Capability is stored for the whole series. Never project it onto a recipe subset.
      return recipe ? rows.map((s) => ({ ...s, cp: null, cpk: null })) : rows;
    },
    retry: false,
    refetchInterval: (q) => (q.state.status === "error" ? false : interval),
  });

  const all = series.isSuccess ? series.data : [];
  const metrics = [...new Set(all.map((s) => s.metric_name))].sort();
  const category = categories.find((c) => c.label === filter);
  const filtered = all.filter(
    (s) =>
      !filter ||
      (category
        ? category.match.test(s.metric_name)
        : "metric/" + s.metric_name === filter),
  );
  const last = Math.max(0, Math.ceil(filtered.length / chartsPerPage) - 1);
  const current = Math.min(page, last);
  const visible = filtered.slice(
    current * chartsPerPage,
    (current + 1) * chartsPerPage,
  );
  function refresh() {
    void client.invalidateQueries({ queryKey: scope });
    if (!recipeId) void recipes.refetch();
  }
  function selectRecipe(id: string) {
    setChoice(id);
    setFilter("");
    setPage(0);
  }

  return (
    <div className="min-w-0 space-y-4 text-slate-900 [--muted-foreground:71,85,105]">
      <Card>
        <CardHeader className="space-y-3">
          <div className="flex flex-wrap justify-between gap-3">
            <div>
              <CardTitle>SPC dashboard</CardTitle>
              <CardDescription>
                Individual observations and stored control flags.
                {interval
                  ? " Refreshes every " +
                    refreshInterval +
                    " seconds while visible."
                  : ""}
              </CardDescription>
            </div>
            <div className="flex flex-wrap gap-2">
              {filtered.length > 0 && (
                <SaveRecord
                  name="cvd-spc-series"
                  data={{
                    process_mode_id: processModId ?? null,
                    cvd_recipe_id: recipe ?? null,
                    series: filtered,
                  }}
                >
                  Export series JSON
                </SaveRecord>
              )}
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={series.isFetching}
                onClick={refresh}
              >
                <RefreshCw className="mr-2" size={15} />
                Refresh SPC
              </Button>
            </div>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            {recipeId ? (
              <p className="text-sm break-all">Recipe {recipeId}</p>
            ) : (
              <div className="space-y-2 min-w-0">
                <label className="grid gap-1 font-medium text-sm">
                  Recipe
                  <select
                    className="min-w-0 rounded border bg-white w-full p-2 font-normal"
                    value={choice}
                    onChange={(e) => selectRecipe(e.target.value)}
                  >
                    <option value="">All recipes</option>
                    {choice && !options.some((r) => r.id === choice) && (
                      <option value={choice}>{choice}</option>
                    )}
                    {options.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name} · {r.id.slice(0, 8)}
                      </option>
                    ))}
                  </select>
                </label>
                {recipes.isPending ? (
                  <p role="status" className="text-sm">
                    Loading recipe options…
                  </p>
                ) : recipes.isError ? (
                  <ReadFailure
                    title="Recipe options could not be loaded."
                    retry={() =>
                      void (recipes.isFetchNextPageError
                        ? recipes.fetchNextPage()
                        : recipes.refetch())
                    }
                  />
                ) : recipes.hasNextPage ? (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={recipes.isFetching}
                    onClick={() => void recipes.fetchNextPage()}
                  >
                    Load more recipes
                  </Button>
                ) : null}
              </div>
            )}
            <label className="flex flex-col gap-1 min-w-0 font-medium text-sm">
              Metric
              <select
                className="min-w-0 rounded border bg-white w-full p-2 font-normal"
                value={filter}
                onChange={(e) => {
                  setFilter(e.target.value);
                  setPage(0);
                }}
              >
                <option value="">All metrics</option>
                <optgroup label="Categories">
                  {categories.map((c) => (
                    <option key={c.label} value={c.label}>
                      {c.label}
                    </option>
                  ))}
                </optgroup>
                {filter.startsWith("metric/") &&
                  !metrics.includes(filter.slice(7)) && (
                    <option value={filter}>{filter.slice(7)}</option>
                  )}
                {!!metrics.length && (
                  <optgroup label="Recorded metrics">
                    {metrics.map((metric) => (
                      <option key={metric} value={"metric/" + metric}>
                        {metric}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </label>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {series.isPending ? (
            <p role="status">Loading SPC series…</p>
          ) : series.isError ? (
            <ReadFailure
              title="SPC series could not be loaded."
              retry={refresh}
            />
          ) : !filtered.length ? (
            <p role="status" className="text-sm text-muted-foreground">
              No SPC series match the selected filters.
            </p>
          ) : (
            <Summary series={filtered} recipe={recipe} />
          )}
          {last > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={!current}
                onClick={() => setPage(current - 1)}
              >
                Previous
              </Button>
              <span className="text-sm">
                Chart page {current + 1} of {last + 1}
              </span>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={current === last}
                onClick={() => setPage(current + 1)}
              >
                Next
              </Button>
            </div>
          )}
        </CardContent>
      </Card>
      <div className="grid min-w-0 grid-cols-1 gap-4 xl:grid-cols-2">
        {visible.map((s) => (
          <SPCChart
            key={[recipe, s.id].join("/")}
            series={s}
            scope={scope}
            recipeId={recipe}
            interval={interval}
          />
        ))}
      </div>
    </div>
  );
}

function Summary({ series, recipe }: { series: SPCSeries[]; recipe?: string }) {
  return (
    <>
      <Fields
        items={[
          ["Matching series", series.length],
          [
            "Series with flags",
            series.filter((s) => s.violation_count > 0).length,
          ],
          ["Recorded points", series.reduce((n, s) => n + s.point_count, 0)],
          ["Flagged points", series.reduce((n, s) => n + s.violation_count, 0)],
        ]}
      />
      <p className="text-sm text-muted-foreground">
        Counts cover all matching observations. Each chart shows a recent
        window.
        {recipe
          ? " Only points linked to runs for this recipe are included. This subset has no separate capability estimates."
          : " Stored Cp and Cpk apply to each series. Their calculation window is unavailable."}
      </p>
    </>
  );
}
