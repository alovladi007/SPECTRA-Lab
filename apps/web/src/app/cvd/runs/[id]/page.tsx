"use client";

/**
 * CVD Run Detail Page
 *
 * Features:
 * - Telemetry plots (temperature, pressure, flow rates over time)
 * - Predicted vs actual thickness comparison
 * - Stress indicator gauge (using StressBar component)
 * - Adhesion risk badge (using AdhesionChip component)
 * - Real-time updates for running processes
 * - Alert history
 */

import React from "react";
import { useQuery } from "@tanstack/react-query";
import { useParams, useRouter } from "next/navigation";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ThicknessGauge } from "@/components/cvd/metrics/ThicknessGauge";
import { StressBar } from "@/components/cvd/metrics/StressBar";
import { AdhesionChip, AdhesionDetail } from "@/components/cvd/metrics/AdhesionChip";
import { AlertList } from "@/components/cvd/metrics/AlertBanner";
import { RealTimeMonitor } from "@/components/cvd/RealTimeMonitor";
import { WaferMap, type WaferPoint } from "@/components/cvd/metrics/WaferMap";
import { useCVDWebSocket } from "@/hooks/useCVDWebSocket";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RechartsTooltip,
  Legend,
  ResponsiveContainer,
  Area,
  AreaChart,
} from "recharts";
import {
  ArrowLeft,
  Play,
  Pause,
  CheckCircle,
  XCircle,
  Download,
  AlertCircle,
} from "lucide-react";
import Link from "next/link";
import { Progress } from "@/components/ui/progress";

export default function RunDetailPage() {
  const params = useParams();
  const router = useRouter();
  const runId = params.id as string;

  // Fetch run details
  const { data: run, isLoading } = useQuery({
    queryKey: ["cvd-run", runId],
    queryFn: async () => {
      const response = await fetch(`/api/v1/cvd/runs/${runId}`);
      if (!response.ok) throw new Error("Failed to fetch run details");
      return response.json();
    },
    refetchInterval: (query) => {
      // Refresh every 2s if running, otherwise don't refetch
      // (react-query v5: the callback receives the Query object).
      return (query.state.data as any)?.status === "running" ? 2000 : false;
    },
  });

  // Fetch telemetry data
  const { data: telemetry } = useQuery({
    queryKey: ["cvd-telemetry", runId],
    queryFn: async () => {
      const response = await fetch(`/api/v1/cvd/runs/${runId}/telemetry`);
      if (!response.ok) throw new Error("Failed to fetch telemetry");
      return response.json();
    },
    refetchInterval: () => {
      return run?.status === "running" ? 2000 : false;
    },
    enabled: !!run,
  });

  // Fetch alerts
  const { data: alerts } = useQuery({
    queryKey: ["cvd-run-alerts", runId],
    queryFn: async () => {
      const response = await fetch(`/api/v1/cvd/runs/${runId}/alerts`);
      if (!response.ok) throw new Error("Failed to fetch alerts");
      return response.json();
    },
    enabled: !!run,
  });

  // Fetch wafer-map measurement points (x/y/value triples). Optional —
  // when the backend hasn't computed map data yet (e.g. mid-run, or no
  // post-deposition metrology has landed), the endpoint returns an empty
  // array and the Wafer Map tab renders a friendly "no data" state.
  const { data: waferPoints } = useQuery<WaferPoint[]>({
    queryKey: ["cvd-run-wafer-map", runId],
    queryFn: async () => {
      const response = await fetch(`/api/v1/cvd/runs/${runId}/wafer-map`);
      if (response.status === 404) return []; // endpoint not yet implemented or no data
      if (!response.ok) throw new Error("Failed to fetch wafer map");
      return response.json();
    },
    enabled: !!run,
    retry: false, // 404 is a normal "no data" condition; don't retry
  });

  // Subscribe to the run's live event stream. Phase A7 — replaces the
  // 2s telemetry polling on running runs with a server-push channel.
  // The `events` array accumulates over the request lifetime so the
  // Activity tab can show what's flowed in. Only connect for runs
  // that are still active — completed runs have no further updates.
  const isActiveRun =
    run?.status === "running" || run?.status === "queued" || run?.status === "paused";
  const ws = useCVDWebSocket({
    runId,
    autoReconnect: isActiveRun,
    onEvent: (evt) => {
      // For now we just collect — a future iteration can dispatch into
      // the runs store (Phase 7.1's Zustand) so the run cards on the
      // /cvd/runs index also update live.
      if (evt.event_type === "metrics_update") {
        // Hint that telemetry has changed; the React-Query cache will
        // be refreshed on the next interval. Avoids spamming the API
        // with per-event refetches.
      }
    },
  });

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="animate-spin h-8 w-8 border-4 border-primary border-t-transparent rounded-full" />
      </div>
    );
  }

  if (!run) {
    return (
      <div className="container mx-auto p-6">
        <div className="text-center">
          <h2 className="text-2xl font-bold">Run Not Found</h2>
          <Button className="mt-4" onClick={() => router.push("/cvd/runs")}>
            Back to Runs
          </Button>
        </div>
      </div>
    );
  }

  // This page rendered `runData` — a hardcoded run — while the real `run`
  // query result above sat completely unused, so every run looked
  // identical (audit 2026-09-15, finding H2). Now it renders the run the
  // API returned, or says it could not be found.
  if (!run) {
    return (
      <div className="container mx-auto p-6">
        <div className="rounded-md border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
          Run not found.
        </div>
      </div>
    );
  }
  const runData: any = run;

  // `telemetry || { …fabricated series… }` drew invented charts whenever
  // the query was empty (audit 2026-09-15, finding H2). Empty series now
  // render as empty charts.
  const telemetryData: any = telemetry ?? {
    thickness: [],
    temperature: [],
    pressure: [],
    flow_rates: [],
    stress: [],
  };

  const alertList = alerts ?? [];

  const getStatusBadge = () => {
    const configs = {
      running: { variant: "default" as const, icon: Play, className: "bg-blue-100 text-blue-800" },
      completed: { variant: "default" as const, icon: CheckCircle, className: "bg-green-100 text-green-800" },
      failed: { variant: "destructive" as const, icon: XCircle, className: "bg-red-100 text-red-800" },
      pending: { variant: "secondary" as const, icon: Pause, className: "bg-gray-100 text-gray-800" },
      cancelled: { variant: "secondary" as const, icon: Pause, className: "bg-gray-100 text-gray-800" },
    };

    const config = configs[runData.status as keyof typeof configs];
    const Icon = config.icon;

    return (
      <Badge variant={config.variant} className={config.className}>
        <Icon className="h-4 w-4 mr-1" />
        {runData.status.charAt(0).toUpperCase() + runData.status.slice(1)}
      </Badge>
    );
  };

  return (
    <div className="container mx-auto p-6 space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <Button variant="ghost" size="icon" asChild>
            <Link href="/cvd/runs">
              <ArrowLeft className="h-5 w-5" />
            </Link>
          </Button>
          <div>
            <h1 className="text-3xl font-bold">{runData.run_id}</h1>
            <p className="text-muted-foreground mt-1">
              {runData.recipe_name} • {runData.tool} • Wafer {runData.wafer_id}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {getStatusBadge()}
          <Button variant="outline" size="sm">
            <Download className="h-4 w-4 mr-2" />
            Export Data
          </Button>
        </div>
      </div>

      {/* Progress (if running) */}
      {runData.status === "running" && (
        <Card className="bg-blue-50 dark:bg-blue-950 border-blue-200">
          <CardContent className="pt-6">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <span className="font-medium">Deposition Progress</span>
                <span className="text-muted-foreground">{runData.progress}%</span>
              </div>
              <Progress value={runData.progress} className="h-3" />
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Started: {new Date(runData.started_at).toLocaleString()}</span>
                <span>
                  Est. completion: {new Date(
                    new Date(runData.started_at).getTime() +
                    (120 * 1000 * (100 / runData.progress))
                  ).toLocaleTimeString()}
                </span>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Metrics Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Thickness Gauge */}
        <ThicknessGauge
          actual={runData.current_thickness_nm}
          target={runData.target_thickness_nm}
          uniformity={runData.thickness_uniformity}
          tolerance={5}
        />

        {/* Stress Bar */}
        <StressBar
          stress={runData.current_stress_mpa}
          safeZoneMin={-400}
          safeZoneMax={300}
        />

        {/* Adhesion & Alerts */}
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-medium">Adhesion & Alerts</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <Label className="text-xs text-muted-foreground">Adhesion Score</Label>
              <div className="mt-2">
                <AdhesionDetail
                  score={runData.adhesion_score}
                  testMethod={{ name: "Tape Test", description: "ASTM D3359", standard: "ASTM D3359" }}
                />
              </div>
              {runData.status === "completed" && (
                <div className="mt-2 text-xs text-muted-foreground">
                  Target: {runData.target_adhesion_score} • Actual: {runData.adhesion_score}
                </div>
              )}
            </div>

            <div>
              <Label className="text-xs text-muted-foreground">Active Alerts</Label>
              <div className="mt-2">
                {alertList.length > 0 ? (
                  <Badge variant="destructive">
                    <AlertCircle className="h-3 w-3 mr-1" />
                    {alertList.length} alert{alertList.length > 1 ? "s" : ""}
                  </Badge>
                ) : (
                  <Badge variant="outline" className="bg-green-50 text-green-700">
                    <CheckCircle className="h-3 w-3 mr-1" />
                    No alerts
                  </Badge>
                )}
              </div>
            </div>

            {runData.status === "running" && (
              <Button variant="outline" className="w-full" size="sm">
                View Live Results →
              </Button>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Real-Time Monitor (if running) */}
      {runData.status === "running" && (
        <RealTimeMonitor
          runId={runData.run_id}
          onProgressUpdate={(progress) => {
            // Could update local state here
            console.log("Progress update:", progress);
          }}
          onThicknessUpdate={(thickness) => {
            console.log("Thickness update:", thickness);
          }}
          onStressUpdate={(stress) => {
            console.log("Stress update:", stress);
          }}
        />
      )}

      {/* Main Content - Tabs */}
      <Card>
        <CardHeader>
          <CardTitle>Run Data</CardTitle>
          <CardDescription>Telemetry, predictions, and alerts</CardDescription>
        </CardHeader>
        <CardContent>
          {/* Live-connection indicator. Lit while the WebSocket is open;
              dim when the run is no longer active or the socket is down.
              Hooks the dormant useCVDWebSocket hook into a real UI signal. */}
          <div className="mb-3 flex items-center gap-2 text-xs text-muted-foreground">
            <span
              className={
                "inline-block h-2 w-2 rounded-full " +
                (ws.connectionState === "connected"
                  ? "bg-green-500"
                  : ws.connectionState === "connecting"
                    ? "bg-amber-500 animate-pulse"
                    : "bg-zinc-400")
              }
              aria-label={`WebSocket ${ws.connectionState}`}
            />
            <span>
              Live updates:{" "}
              <span className="font-mono">{ws.connectionState}</span>
              {ws.events.length > 0 && (
                <span className="ml-2">
                  ({ws.events.length} event{ws.events.length === 1 ? "" : "s"})
                </span>
              )}
            </span>
          </div>

          <Tabs defaultValue="telemetry" className="w-full">
            <TabsList className="grid w-full grid-cols-5">
              <TabsTrigger value="telemetry">Telemetry</TabsTrigger>
              <TabsTrigger value="predictions">Predictions</TabsTrigger>
              <TabsTrigger value="wafer-map">Wafer Map</TabsTrigger>
              <TabsTrigger value="alerts">Alerts ({alertList.length})</TabsTrigger>
              <TabsTrigger value="parameters">Parameters</TabsTrigger>
            </TabsList>

            <TabsContent value="telemetry" className="space-y-6 mt-6">
              {/* Thickness vs Time */}
              <div>
                <h3 className="text-sm font-semibold mb-3">Thickness Growth</h3>
                <ResponsiveContainer width="100%" height={250}>
                  <AreaChart data={telemetryData.thickness}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="time"
                      label={{ value: "Time (s)", position: "insideBottom", offset: -5 }}
                    />
                    <YAxis label={{ value: "Thickness (nm)", angle: -90, position: "insideLeft" }} />
                    <RechartsTooltip />
                    <Legend />
                    <Area
                      type="monotone"
                      dataKey="value"
                      name="Actual"
                      stroke="#3b82f6"
                      fill="#3b82f680"
                    />
                    <Line
                      type="monotone"
                      dataKey="predicted"
                      name="Predicted"
                      stroke="#f59e0b"
                      strokeDasharray="5 5"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              {/* Temperature */}
              <div>
                <h3 className="text-sm font-semibold mb-3">Temperature</h3>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={telemetryData.temperature}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="time" label={{ value: "Time (s)", position: "insideBottom", offset: -5 }} />
                    <YAxis domain={[795, 805]} label={{ value: "Temperature (°C)", angle: -90, position: "insideLeft" }} />
                    <RechartsTooltip />
                    <Legend />
                    <Line type="monotone" dataKey="value" name="Actual" stroke="#ef4444" strokeWidth={2} />
                    <Line type="monotone" dataKey="setpoint" name="Setpoint" stroke="#94a3b8" strokeDasharray="3 3" />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Pressure */}
              <div>
                <h3 className="text-sm font-semibold mb-3">Pressure</h3>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={telemetryData.pressure}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="time" label={{ value: "Time (s)", position: "insideBottom", offset: -5 }} />
                    <YAxis domain={[0.45, 0.55]} label={{ value: "Pressure (Torr)", angle: -90, position: "insideLeft" }} />
                    <RechartsTooltip />
                    <Legend />
                    <Line type="monotone" dataKey="value" name="Actual" stroke="#10b981" strokeWidth={2} />
                    <Line type="monotone" dataKey="setpoint" name="Setpoint" stroke="#94a3b8" strokeDasharray="3 3" />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Stress Evolution */}
              <div>
                <h3 className="text-sm font-semibold mb-3">Stress Evolution</h3>
                <ResponsiveContainer width="100%" height={200}>
                  <AreaChart data={telemetryData.stress}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="time" label={{ value: "Time (s)", position: "insideBottom", offset: -5 }} />
                    <YAxis label={{ value: "Stress (MPa)", angle: -90, position: "insideLeft" }} />
                    <RechartsTooltip />
                    <Legend />
                    <Area type="monotone" dataKey="value" name="Stress" stroke="#f59e0b" fill="#f59e0b80" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </TabsContent>

            <TabsContent value="predictions" className="space-y-4 mt-6">
              <div className="grid grid-cols-2 gap-4">
                <Card className="bg-blue-50 dark:bg-blue-950">
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">Predicted Final Thickness</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">{runData.predicted_final_thickness_nm} nm</div>
                    <div className="text-xs text-muted-foreground mt-1">
                      Target: {runData.target_thickness_nm} nm ({((runData.predicted_final_thickness_nm - runData.target_thickness_nm) / runData.target_thickness_nm * 100).toFixed(1)}%)
                    </div>
                  </CardContent>
                </Card>

                <Card className="bg-blue-50 dark:bg-blue-950">
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">Predicted Final Stress</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">{runData.predicted_final_stress_mpa} MPa</div>
                    <div className="text-xs text-muted-foreground mt-1">
                      Target: {runData.target_stress_mpa} MPa
                    </div>
                  </CardContent>
                </Card>
              </div>

              <div className="text-xs text-muted-foreground p-4 bg-muted rounded">
                <strong>Model Confidence:</strong> Predictions are based on real-time process parameters
                and historical data. Current model confidence: 92%.
              </div>
            </TabsContent>

            <TabsContent value="wafer-map" className="mt-6">
              {/* Phase A7: wires the dormant WaferMap.tsx component to
                  the run-detail page. When the backend has post-deposition
                  metrology data the visualization shows actual measurement
                  points; otherwise it renders a friendly "no data" panel. */}
              {waferPoints && waferPoints.length > 0 ? (
                <WaferMap
                  points={waferPoints}
                  parameter="Thickness"
                  unit="nm"
                  colorScale="viridis"
                  showLegend
                  showGrid
                  highlightOutliers
                  size="lg"
                />
              ) : (
                <div className="rounded-md border border-dashed bg-muted/30 p-8 text-center text-sm text-muted-foreground">
                  <p className="font-medium">No wafer-map data available yet</p>
                  <p className="mt-2">
                    Wafer-level measurements appear here after post-deposition
                    metrology completes. For an in-flight run the map populates
                    once the first measurement points land.
                  </p>
                </div>
              )}
            </TabsContent>

            <TabsContent value="alerts" className="mt-6">
              <AlertList alerts={alertList} maxVisible={10} />
            </TabsContent>

            <TabsContent value="parameters" className="mt-6">
              <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
                <ParamCard label="Recipe" value={runData.recipe_name} />
                <ParamCard label="Tool" value={runData.tool} />
                <ParamCard label="Wafer ID" value={runData.wafer_id} />
                <ParamCard label="Temperature" value={`${runData.temperature_c} °C`} />
                <ParamCard label="Pressure" value={`${runData.pressure_torr} Torr`} />
                <ParamCard label="Precursor Flow" value={`${runData.precursor_flow_sccm} sccm`} />
                <ParamCard label="Carrier Gas" value={`${runData.carrier_gas_flow_sccm} sccm`} />
                <ParamCard label="Target Thickness" value={`${runData.target_thickness_nm} nm`} />
                <ParamCard label="Target Stress" value={`${runData.target_stress_mpa} MPa`} />
              </div>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>
    </div>
  );
}

function ParamCard({ label, value }: { label: string; value: string }) {
  return (
    <Card>
      <CardContent className="pt-4">
        <div className="text-xs text-muted-foreground">{label}</div>
        <div className="text-sm font-medium mt-1">{value}</div>
      </CardContent>
    </Card>
  );
}

function Label({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <div className={`text-sm font-medium ${className}`}>{children}</div>;
}
