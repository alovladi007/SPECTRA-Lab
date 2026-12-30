"use client";

/**
 * CVD Workspace Page
 * Main workspace for CVD operations - integrated with all CVD components
 */

import React, { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  Activity,
  Beaker,
  ChevronRight,
  Database,
  Play,
  Plus,
  RefreshCw,
  TrendingUp,
  Zap,
  BarChart3,
} from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

// API client
import {
  cvdApi,
  type CVDRun,
  type CVDRecipe,
  type CVDProcessMode,
} from "@/lib/api/cvd";

// CVD Components
import { RunDetailTelemetry } from "@/components/cvd/RunDetailTelemetry";
import RecipeEditor, { type RecipeData } from "@/components/cvd/RecipeEditor";
import RecipeReview, { ApprovalRecord } from "@/components/cvd/RecipeReview";
import RunConfigurationWizard from "@/components/cvd/RunConfigurationWizard";
import SPCDashboard from "@/components/cvd/SPCDashboard";

import { useAuthStore } from "@/stores";
import { checkRun, inProgress } from "@/components/cvd/RunDetailShared";
import RunMeasurements from "@/components/cvd/RunMeasurements";

// Different instruments can store a vendor-specific profile. Preserve it
// verbatim and decline to edit it with the zone/gas editor.
function editorData(r: CVDRecipe): RecipeData | undefined {
  if (
    !Array.isArray(r.temperature_profile?.zones) ||
    !Array.isArray(r.gas_flows?.gases) ||
    !r.pressure_setpoints ||
    !Array.isArray(r.recipe_steps) ||
    !r.recipe_steps.every((step) => step && Number.isFinite(step.duration_s)) ||
    !r.temperature_profile.zones.every(
      (z: unknown) => z && typeof z === "object",
    ) ||
    !r.gas_flows.gases.every((g: unknown) => g && typeof g === "object")
  )
    return;
  const copy = r.status !== "draft";
  return structuredClone({
    name: copy ? r.name + " (copy)" : r.name,
    description: r.description ?? "",
    process_mode_id: r.process_mode_id,
    film_target: r.film_target,
    temperature_profile: r.temperature_profile,
    gas_flows: r.gas_flows,
    pressure_profile: r.pressure_setpoints,
    plasma_settings: r.plasma_settings,
    recipe_steps: r.recipe_steps,
    tags: r.tags ?? [],
    version: String(copy ? r.version + 1 : r.version),
    process_time_s: r.recipe_steps.reduce(
      (sum, step) => sum + step.duration_s,
      0,
    ),
    target_thickness_nm: r.thickness_target_nm,
    target_uniformity_pct: r.uniformity_target_pct,
  }) as RecipeData;
}

export default function CVDWorkspacePage() {
  const [mounted, setMounted] = useState(false);
  const user = useAuthStore((s) => s.user);
  const loading = useAuthStore((s) => s.loading);
  useEffect(() => setMounted(true), []);
  if (!mounted || loading) return null;
  if (!user?.organization_id) {
    return (
      <main className="p-6">
        <Link href="/login" className="underline">
          Sign in
        </Link>{" "}
        to view your organization’s CVD records.
      </main>
    );
  }
  return (
    <Workspace
      key={[user.id, user.organization_id, user.role].join("/")}
      userId={user.id}
      organizationId={user.organization_id}
      canEdit={["admin", "pi", "engineer"].includes(user.role)}
      canReview={["admin", "pi"].includes(user.role)}
    />
  );
}

function Workspace({
  organizationId,
  userId,
  canEdit,
  canReview,
}: {
  organizationId: string;
  userId: string;
  canEdit: boolean;
  canReview: boolean;
}) {
  const path = usePathname();
  const [activeTab, setActiveTab] = useState(
    path === "/cvd/recipes" ? "recipes" : "overview",
  );
  const [recipeSearch, setRecipeSearch] = useState("");
  const client = useQueryClient();
  const [selectedProcessMode, setSelectedProcessMode] = useState<string | null>(
    null,
  );
  const [selectedRun, setSelectedRun] = useState<string | null>(null);
  const [isCreateRecipeOpen, setIsCreateRecipeOpen] = useState(false);
  const [isLaunchRunOpen, setIsLaunchRunOpen] = useState(false);
  const launchPending = useRef(false);
  const [editingRecipe, setEditingRecipe] = useState<CVDRecipe | null>(null);
  const [reviewingId, setReviewingId] = useState<string | null>(null);
  const [approvedName, setApprovedName] = useState<string | null>(null);

  const modesQuery = useQuery({
    queryKey: ["cvd", organizationId, "process-modes", userId],
    queryFn: async () => {
      const rows = await cvdApi.getProcessModes();
      if (!Array.isArray(rows) || rows.some((r) => r.org_id !== organizationId))
        throw Error("Invalid process mode association");
      return rows;
    },
  });
  const recipesQuery = useQuery({
    queryKey: ["cvd", organizationId, "recipes", userId, selectedProcessMode],
    queryFn: async () => {
      const rows = await cvdApi.getRecipes(
        selectedProcessMode ? { process_mode_id: selectedProcessMode } : {},
      );
      if (
        !Array.isArray(rows) ||
        rows.some(
          (r) =>
            r.org_id !== organizationId ||
            (selectedProcessMode &&
              r.process_mode_id !== selectedProcessMode) ||
            (r.process_mode && r.process_mode.org_id !== organizationId),
        )
      )
        throw Error("Invalid recipe association");
      return rows;
    },
  });
  const runQuery = useQuery({
    queryKey: ["cvd", organizationId, "runs", userId],
    queryFn: async () =>
      (await cvdApi.getRuns({ limit: 50 })).map((r) =>
        checkRun(r, organizationId),
      ),
    refetchInterval: (q) => (q.state.status === "error" ? false : 5000),
  });
  const processModes = modesQuery.isError ? undefined : modesQuery.data;
  const recipes = recipesQuery.isError ? undefined : recipesQuery.data;
  const runs = runQuery.isError ? undefined : runQuery.data;
  const visibleRecipes = recipes?.filter((recipe) =>
    [
      recipe.name,
      recipe.description,
      recipe.film_target,
      recipe.status,
      ...(recipe.tags ?? []),
    ]
      .join(" ")
      .toLowerCase()
      .includes(recipeSearch.trim().toLowerCase()),
  );
  const isLoadingRuns = runQuery.isLoading;
  const isLoadingProcessModes = modesQuery.isLoading;
  const isLoadingRecipes = recipesQuery.isLoading;
  const failed = [
    modesQuery.isError && "process modes",
    recipesQuery.isError && "recipes",
    runQuery.isError && "runs",
  ].filter(Boolean);
  const refresh = () => {
    void runQuery.refetch();
    void recipesQuery.refetch();
    void modesQuery.refetch();
    if (selectedRun)
      void client.invalidateQueries({
        queryKey: [
          "cvd",
          organizationId,
          "history",
          userId,
          "telemetry",
          selectedRun,
        ],
      });
    void client.invalidateQueries({
      queryKey: ["cvd", organizationId, "measurements"],
    });
  };

  const activeRuns = runs?.filter((r) => inProgress(r.status)) ?? [];
  const monitored = runs?.find(
    (r) => r.id === selectedRun && r.org_id === organizationId,
  );

  // Get status badge color
  const getStatusColor = (status: string) => {
    const colors: Record<string, string> = {
      QUEUED: "bg-gray-500",
      INITIALIZING: "bg-blue-500",
      PUMPING_DOWN: "bg-cyan-500",
      HEATING: "bg-orange-500",
      STABILIZING: "bg-yellow-500",
      PROCESSING: "bg-green-500",
      COOLING: "bg-purple-500",
      VENTING: "bg-indigo-500",
      RUNNING: "bg-blue-600",
      PAUSED: "bg-yellow-700",
      FAILED: "bg-red-600",
      SUCCEEDED: "bg-green-600",
      ABORTED: "bg-red-500",
      ERROR: "bg-red-600",
    };
    return colors[status.toUpperCase()] || "bg-gray-500";
  };

  const closeReview = (approved?: CVDRecipe) => {
    setReviewingId(null);
    if (approved) {
      setApprovedName(approved.name);
      client.setQueryData<CVDRecipe[]>(
        ["cvd", organizationId, "recipes", userId, selectedProcessMode],
        (rows) => rows?.map((row) => (row.id === approved.id ? approved : row)),
      );
    }
    // Refresh even on cancellation, stale reviews or lost HTTP responses.
    for (const key of ["recipes", "approved-recipes", "overview"])
      void client.invalidateQueries({ queryKey: ["cvd", organizationId, key] });
  };

  const handleRecipeSave = async (recipe: RecipeData) => {
    if (!canEdit) throw Error("Draft editing is unavailable.");
    const payload = {
      name: recipe.name.trim(),
      description: recipe.description,
      version: Number(recipe.version),
      film_target: recipe.film_target.trim(),
      thickness_target_nm: recipe.target_thickness_nm,
      uniformity_target_pct: recipe.target_uniformity_pct,
      gas_flows: recipe.gas_flows,
      temperature_profile: recipe.temperature_profile,
      pressure_setpoints: recipe.pressure_profile,
      recipe_steps: recipe.recipe_steps,
      tags: recipe.tags,
      plasma_settings: recipe.plasma_settings,
    };
    if (editingRecipe?.status === "draft") {
      await cvdApi.updateRecipe(editingRecipe.id, payload);
    } else {
      await cvdApi.createRecipe({
        ...payload,
        process_mode_id: recipe.process_mode_id,
      });
    }
    setRecipeSearch("");
    void client.invalidateQueries({
      queryKey: ["cvd", organizationId, "recipes"],
    });
    setIsCreateRecipeOpen(false);
    setEditingRecipe(null);
  };

  return (
    <div className="container mx-auto p-4 sm:p-6 space-y-6 bg-slate-50 text-slate-900 [--muted-foreground:71,85,105]">
      {/* Header */}
      <div className="flex flex-wrap gap-3 items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">CVD Workspace</h1>
          <p className="text-muted-foreground">
            Chemical vapor deposition ·{" "}
            <Link href="/cvd" className="underline">
              Overview
            </Link>{" "}
            ·{" "}
            <Link href="/cvd/runs" className="underline">
              Run history
            </Link>
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={refresh}>
            <RefreshCw className="mr-2 h-4 w-4" />
            Refresh
          </Button>
          {canEdit && (
            <Button
              variant="default"
              size="sm"
              onClick={() => setIsLaunchRunOpen(true)}
            >
              <Play className="mr-2 h-4 w-4" />
              Launch Run
            </Button>
          )}
        </div>
      </div>

      <Separator />

      {failed.length > 0 && (
        <Alert variant="destructive">
          <AlertTitle>Data unavailable</AlertTitle>
          <AlertDescription>
            Could not retrieve {failed.join(", ")}. Refresh to retry.
          </AlertDescription>
        </Alert>
      )}
      <Tabs
        value={activeTab}
        onValueChange={setActiveTab}
        className="space-y-4"
      >
        <TabsList className="grid w-full h-auto grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
          <TabsTrigger value="overview">
            <Activity className="mr-2 h-4 w-4" />
            Overview
          </TabsTrigger>
          <TabsTrigger value="process-modes">
            <Database className="mr-2 h-4 w-4" />
            Process Modes
          </TabsTrigger>
          <TabsTrigger value="recipes">
            <Beaker className="mr-2 h-4 w-4" />
            Recipes
          </TabsTrigger>
          <TabsTrigger value="runs">
            <Play className="mr-2 h-4 w-4" />
            Active Runs
          </TabsTrigger>
          <TabsTrigger value="monitoring">
            <Zap className="mr-2 h-4 w-4" />
            Monitoring
          </TabsTrigger>
          <TabsTrigger value="spc">
            <TrendingUp className="mr-2 h-4 w-4" />
            SPC
          </TabsTrigger>
        </TabsList>

        {/* Overview Tab */}
        <TabsContent value="overview" className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  Active Runs
                </CardTitle>
                <Activity className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {runs ? activeRuns.length : "—"}
                </div>
                <p className="text-xs text-muted-foreground">
                  Running, queued or paused among the latest 50
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  Process Modes
                </CardTitle>
                <Database className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {processModes?.length ?? "—"}
                </div>
                <p className="text-xs text-muted-foreground">
                  Registered modes loaded
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Recipes</CardTitle>
                <Beaker className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {recipes?.length ?? "—"}
                </div>
                <p className="text-xs text-muted-foreground">
                  {selectedProcessMode
                    ? "Loaded for selected mode"
                    : "Loaded across all modes"}
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Succeeded</CardTitle>
                <TrendingUp className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {runs?.filter((r) => r.status.toUpperCase() === "SUCCEEDED")
                    .length ?? "—"}
                </div>
                <p className="text-xs text-muted-foreground">
                  Among the latest 50 runs
                </p>
              </CardContent>
            </Card>
          </div>

          {/* Recent Runs */}
          <Card>
            <CardHeader>
              <CardTitle>Recent Runs</CardTitle>
              <CardDescription>Latest CVD process runs</CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Run ID</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Lot ID</TableHead>
                    <TableHead>Wafers</TableHead>
                    <TableHead>Duration</TableHead>
                    <TableHead>Created</TableHead>
                    <TableHead>Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {!runs?.length && (
                    <TableRow>
                      <TableCell colSpan={7}>
                        {isLoadingRuns
                          ? "Loading runs…"
                          : runQuery.isError
                            ? "Runs unavailable"
                            : "No runs recorded"}
                      </TableCell>
                    </TableRow>
                  )}
                  {runs?.slice(0, 10).map((run: CVDRun) => (
                    <TableRow key={run.id}>
                      <TableCell className="font-mono text-sm">
                        <Link
                          className="underline"
                          href={"/cvd/runs/" + run.id}
                        >
                          {run.id.slice(0, 8)}…
                        </Link>
                      </TableCell>
                      <TableCell>
                        <Badge className={getStatusColor(run.status)}>
                          {run.status}
                        </Badge>
                      </TableCell>
                      <TableCell>{run.lot_id || "-"}</TableCell>
                      <TableCell>{run.wafer_ids?.length ?? "—"}</TableCell>
                      <TableCell>
                        {run.duration_seconds != null
                          ? `${Math.round(run.duration_seconds / 60)}m`
                          : "-"}
                      </TableCell>
                      <TableCell className="text-xs">
                        {new Date(run.created_at).toLocaleString()}
                      </TableCell>
                      <TableCell>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => {
                            setSelectedRun(run.id);
                            setActiveTab("monitoring");
                          }}
                        >
                          Monitor
                          <ChevronRight className="ml-1 h-4 w-4" />
                        </Button>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          {runs && (
            <RunMeasurements
              userId={userId}
              organizationId={organizationId}
              runs={runs}
            />
          )}
        </TabsContent>

        {/* Process Modes Tab */}
        <TabsContent value="process-modes" className="space-y-4">
          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center gap-2 justify-between">
                <div>
                  <CardTitle>CVD Process Modes</CardTitle>
                  <CardDescription>
                    Available CVD variants and configurations (PECVD, LPCVD,
                    MOCVD, AACVD)
                  </CardDescription>
                </div>
              </div>
            </CardHeader>
            <CardContent>
              {modesQuery.isError ? null : isLoadingProcessModes ? (
                <div className="flex items-center justify-center p-8">
                  <RefreshCw className="h-6 w-6 animate-spin" />
                </div>
              ) : processModes && processModes.length > 0 ? (
                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
                  {processModes.map((mode: CVDProcessMode) => (
                    <Card
                      key={mode.id}
                      role="button"
                      tabIndex={0}
                      aria-pressed={selectedProcessMode === mode.id}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          event.currentTarget.click();
                        }
                      }}
                      className={`cursor-pointer transition-all hover:shadow-md ${
                        selectedProcessMode === mode.id
                          ? "ring-2 ring-primary"
                          : ""
                      }`}
                      onClick={() => {
                        setEditingRecipe(null);
                        setIsCreateRecipeOpen(false);
                        setRecipeSearch("");
                        setSelectedProcessMode(mode.id);
                        setActiveTab("recipes");
                      }}
                    >
                      <CardHeader>
                        <div className="flex items-start justify-between">
                          <div>
                            <CardTitle className="text-lg">
                              {mode.name ||
                                mode.variant ||
                                `${mode.pressure_mode}-${mode.energy_mode}`}
                            </CardTitle>
                            <CardDescription className="text-xs">
                              {mode.description}
                            </CardDescription>
                          </div>
                          {mode.variant && (
                            <Badge variant="outline">{mode.variant}</Badge>
                          )}
                        </div>
                      </CardHeader>
                      <CardContent>
                        <div className="space-y-2 text-sm">
                          <div className="flex justify-between">
                            <span className="text-muted-foreground">
                              Pressure:
                            </span>
                            <span className="font-medium">
                              {mode.pressure_mode}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-muted-foreground">
                              Energy:
                            </span>
                            <span className="font-medium">
                              {mode.energy_mode}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-muted-foreground">
                              Reactor:
                            </span>
                            <span className="font-medium">
                              {mode.reactor_type}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-muted-foreground">
                              Chemistry:
                            </span>
                            <span className="font-medium">
                              {mode.chemistry_type}
                            </span>
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  ))}
                </div>
              ) : (
                <Alert>
                  <Database className="h-4 w-4" />
                  <AlertTitle>No Process Modes Found</AlertTitle>
                  <AlertDescription>
                    No process modes have been configured for this organization.
                  </AlertDescription>
                </Alert>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Recipes Tab */}
        <TabsContent value="recipes" className="space-y-4">
          {isCreateRecipeOpen || editingRecipe ? (
            <RecipeEditor
              processModeId={
                editingRecipe?.process_mode_id ?? selectedProcessMode ?? ""
              }
              hasPlasma={
                processModes?.find(
                  (pm: CVDProcessMode) =>
                    pm.id ===
                    (editingRecipe?.process_mode_id ?? selectedProcessMode),
                )?.energy_mode === "plasma"
              }
              initialRecipe={
                editingRecipe ? editorData(editingRecipe) : undefined
              }
              copy={!!editingRecipe && editingRecipe.status !== "draft"}
              onSave={handleRecipeSave}
              onCancel={() => {
                setIsCreateRecipeOpen(false);
                setEditingRecipe(null);
              }}
            />
          ) : (
            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center gap-2 justify-between">
                  <div>
                    <CardTitle>Recipes</CardTitle>
                    <CardDescription>
                      Choose a mode to create a draft. An independent PI or
                      administrator can approve it for simulation. Copy an
                      approved recipe to make changes.
                    </CardDescription>
                  </div>
                  <Button
                    disabled={!canEdit || !selectedProcessMode}
                    size="sm"
                    onClick={() => setIsCreateRecipeOpen(true)}
                  >
                    <Plus className="mr-2 h-4 w-4" />
                    Create Recipe
                  </Button>
                </div>
              </CardHeader>
              <CardContent>
                <div className="grid sm:grid-cols-2 gap-3 mb-4">
                  <label className="text-sm">
                    Process mode
                    <select
                      value={selectedProcessMode ?? ""}
                      onChange={(e) =>
                        setSelectedProcessMode(e.target.value || null)
                      }
                      className="block bg-background w-full p-2 rounded-md border mt-1"
                    >
                      <option value="">All modes</option>
                      {processModes?.map((mode) => (
                        <option key={mode.id} value={mode.id}>
                          {mode.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="text-sm">
                    Search up to 100 loaded recipes
                    <input
                      type="search"
                      value={recipeSearch}
                      onChange={(e) => setRecipeSearch(e.target.value)}
                      className="block bg-background w-full p-2 rounded-md border mt-1"
                    />
                  </label>
                </div>
                {approvedName && (
                  <div
                    role="status"
                    className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-md border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-950"
                  >
                    <div className="min-w-0 break-words">
                      <strong>Approved for simulation</strong>
                      <p>{approvedName} · Review saved. No run was started.</p>
                    </div>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => setApprovedName(null)}
                    >
                      Dismiss
                    </Button>
                  </div>
                )}
                {recipesQuery.isError ? null : isLoadingRecipes ? (
                  <div className="flex items-center justify-center p-8">
                    <RefreshCw className="h-6 w-6 animate-spin" />
                  </div>
                ) : visibleRecipes && visibleRecipes.length > 0 ? (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Name</TableHead>
                        <TableHead>Target Thickness</TableHead>
                        <TableHead>Film</TableHead>
                        <TableHead>Version</TableHead>
                        <TableHead>Status</TableHead>
                        <TableHead>Actions</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {visibleRecipes.map((recipe: CVDRecipe) => (
                        <TableRow key={recipe.id}>
                          <TableCell>
                            <div>
                              <div className="font-medium">{recipe.name}</div>
                              <details>
                                <summary className="text-xs underline cursor-pointer">
                                  Profile and steps
                                </summary>
                                <pre className="text-xs whitespace-pre-wrap max-h-64 max-w-xs overflow-auto">
                                  {JSON.stringify(
                                    {
                                      mode:
                                        recipe.process_mode?.name ??
                                        recipe.process_mode_id,
                                      temperature: recipe.temperature_profile,
                                      gas: recipe.gas_flows,
                                      pressure: recipe.pressure_setpoints,
                                      plasma: recipe.plasma_settings,
                                      steps: recipe.recipe_steps,
                                      tags: recipe.tags,
                                    },
                                    null,
                                    2,
                                  )}
                                </pre>
                              </details>
                              {recipe.description && (
                                <div className="text-xs text-muted-foreground">
                                  {recipe.description}
                                </div>
                              )}
                            </div>
                          </TableCell>
                          <TableCell>{recipe.thickness_target_nm} nm</TableCell>
                          <TableCell>{recipe.film_target}</TableCell>
                          <TableCell>{recipe.version}</TableCell>
                          <TableCell>
                            {recipe.status}
                            <ApprovalRecord recipe={recipe} />
                            {canReview &&
                              recipe.status === "draft" &&
                              recipe.created_by_id &&
                              (recipe.created_by_id === userId ? (
                                <p className="text-xs text-slate-600">
                                  Another reviewer is required.
                                </p>
                              ) : (
                                <Button
                                  size="sm"
                                  variant="outline"
                                  className="mt-1 block whitespace-nowrap"
                                  onClick={() => {
                                    setApprovedName(null);
                                    setReviewingId(recipe.id);
                                  }}
                                >
                                  Review draft
                                </Button>
                              ))}
                          </TableCell>
                          <TableCell>
                            {!canEdit ? (
                              "Read only"
                            ) : editorData(recipe) ? (
                              <Button
                                size="sm"
                                variant="ghost"
                                onClick={() => setEditingRecipe(recipe)}
                              >
                                {recipe.status === "draft"
                                  ? "Edit"
                                  : "Copy as draft"}
                                <ChevronRight className="ml-1 h-4 w-4" />
                              </Button>
                            ) : (
                              "External profile"
                            )}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ) : (
                  <Alert>
                    <Beaker className="h-4 w-4" />
                    <AlertTitle>No Recipes Found</AlertTitle>
                    <AlertDescription>
                      No recipe matches this mode and search.
                    </AlertDescription>
                  </Alert>
                )}
              </CardContent>
            </Card>
          )}
        </TabsContent>

        {/* Active Runs Tab */}
        <TabsContent value="runs" className="space-y-4">
          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center gap-2 justify-between">
                <div>
                  <CardTitle>Active Process Runs</CardTitle>
                  <CardDescription>
                    Running, queued or paused among the latest 50 runs
                  </CardDescription>
                </div>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => void runQuery.refetch()}
                >
                  <RefreshCw className="mr-2 h-4 w-4" />
                  Refresh
                </Button>
              </div>
            </CardHeader>
            <CardContent>
              {runQuery.isError ? null : isLoadingRuns ? (
                <div className="flex items-center justify-center p-8">
                  <RefreshCw className="h-6 w-6 animate-spin" />
                </div>
              ) : !runs ? null : activeRuns.length > 0 ? (
                <div className="space-y-4">
                  {activeRuns.map((run: CVDRun) => (
                    <Card
                      key={run.id}
                      className="border-l-4 border-l-green-500"
                    >
                      <CardHeader>
                        <div className="flex flex-wrap items-center gap-2 justify-between">
                          <div>
                            <CardTitle className="text-base">
                              Run {run.id.slice(0, 8)}
                            </CardTitle>
                            <CardDescription>Lot: {run.lot_id}</CardDescription>
                          </div>
                          <div className="flex items-center gap-2">
                            <Badge className={getStatusColor(run.status)}>
                              {run.status}
                            </Badge>
                            <Button
                              size="sm"
                              onClick={() => {
                                setSelectedRun(run.id);
                                setActiveTab("monitoring");
                              }}
                            >
                              Monitor
                            </Button>
                          </div>
                        </div>
                      </CardHeader>
                      <CardContent>
                        <div className="grid grid-cols-4 gap-4 text-sm">
                          <div>
                            <span className="text-muted-foreground">
                              Wafers:
                            </span>
                            <span className="ml-2 font-medium">
                              {run.wafer_ids?.length ?? "—"}
                            </span>
                          </div>
                          <div>
                            <span className="text-muted-foreground">
                              Started:
                            </span>
                            <span className="ml-2 font-medium">
                              {run.start_time
                                ? new Date(run.start_time).toLocaleTimeString()
                                : "-"}
                            </span>
                          </div>
                          <div>
                            <span className="text-muted-foreground">
                              Duration:
                            </span>
                            <span className="ml-2 font-medium">
                              {run.duration_seconds != null
                                ? `${Math.round(run.duration_seconds / 60)}m`
                                : "-"}
                            </span>
                          </div>
                          <div>
                            <span className="text-muted-foreground">
                              Recipe:
                            </span>
                            <span className="ml-2 font-medium">
                              {run.cvd_recipe_id.slice(0, 8)}
                            </span>
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  ))}
                </div>
              ) : (
                <Alert>
                  <Play className="h-4 w-4" />
                  <AlertTitle>No Active Runs</AlertTitle>
                  <AlertDescription>
                    No active runs were found among the 50 most recent records.
                  </AlertDescription>
                </Alert>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="monitoring" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Run monitoring</CardTitle>
              <CardDescription>
                Choose a run to inspect its recorded readings. The latest page
                refreshes while the run is active.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {runQuery.isError ? (
                <p role="alert">Run list unavailable. Refresh to retry.</p>
              ) : isLoadingRuns ? (
                <p role="status">Loading runs…</p>
              ) : (
                <label className="grid min-w-0 gap-1 text-sm">
                  Recent run
                  <select
                    className="min-w-0 w-full bg-white p-2 text-slate-900 border rounded"
                    value={selectedRun ?? ""}
                    onChange={(e) => setSelectedRun(e.target.value || null)}
                  >
                    <option value="">
                      {runs?.length ? "Select a run" : "No runs recorded"}
                    </option>
                    {selectedRun && !monitored && (
                      <option value={selectedRun}>
                        Outside the latest 50 runs
                      </option>
                    )}
                    {runs?.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.run_number || r.id} · {r.status}
                        {r.lot_id ? " · " + r.lot_id : ""}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <Link
                className="text-sm underline inline-block"
                href={selectedRun ? "/cvd/runs/" + selectedRun : "/cvd/runs"}
              >
                {selectedRun
                  ? "View run details and measurements"
                  : "View all runs"}
              </Link>
            </CardContent>
          </Card>
          {monitored && (
            <RunDetailTelemetry
              key={monitored.id}
              run={monitored}
              scope={{
                org: organizationId,
                key: ["cvd", organizationId, "history", userId],
              }}
            />
          )}
        </TabsContent>

        {/* SPC Tab */}
        <TabsContent value="spc" className="space-y-4">
          {selectedProcessMode ? (
            <SPCDashboard
              organizationId={organizationId}
              processModId={selectedProcessMode}
              autoRefresh={true}
              refreshInterval={10}
            />
          ) : (
            <Alert>
              <BarChart3 className="h-4 w-4" />
              <AlertTitle>Select a Process Mode</AlertTitle>
              <AlertDescription>
                Please select a process mode from the Process Modes tab to view
                SPC charts and process capability metrics.
              </AlertDescription>
            </Alert>
          )}
        </TabsContent>
      </Tabs>

      {canReview && reviewingId && (
        <RecipeReview
          key={reviewingId}
          recipeId={reviewingId}
          reviewerId={userId}
          organizationId={organizationId}
          onClose={closeReview}
        />
      )}

      {/* Launch Run Wizard Dialog */}
      <Dialog
        open={canEdit && isLaunchRunOpen}
        onOpenChange={(open) => {
          if (!launchPending.current) setIsLaunchRunOpen(open);
        }}
      >
        <DialogContent className="sm:max-w-[900px] max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Launch CVD Run</DialogTitle>
            <DialogDescription>
              Configure and launch new CVD process run(s) using the step-by-step
              wizard
            </DialogDescription>
          </DialogHeader>
          <RunConfigurationWizard
            onSubmittingChange={(pending) => {
              launchPending.current = pending;
            }}
            organizationId={organizationId}
            onRunCreated={() => {
              setIsLaunchRunOpen(false);
              void runQuery.refetch();
            }}
            onCancel={() => {
              if (!launchPending.current) setIsLaunchRunOpen(false);
            }}
          />
        </DialogContent>
      </Dialog>
    </div>
  );
}
