/**
 * CVD Platform API Client
 * TypeScript client for CVD REST API
 */

import { getAccessToken } from "@/lib/api-client";

// Browser → proxy-relative base ('/api/v1') so requests route through the Next
// dev proxy (next.config.js rewrites /api/v1/cvd/* → :8001) instead of a
// CORS-blocked cross-origin call to :8001. This client's paths omit /api/v1
// (e.g. `${base}/cvd/runs`), so the browser base carries it. SSR keeps the
// absolute URL.
const isBrowser = typeof window !== "undefined";
const API_BASE_URL = isBrowser
  ? "/api/v1"
  : process.env.NEXT_PUBLIC_ANALYSIS_API_URL || "http://localhost:8001/api/v1";

// ============================================================================
// Types
// ============================================================================

export interface CVDProcessMode {
  name: string;
  id: string;
  org_id: string;
  pressure_mode: string;
  energy_mode: string;
  reactor_type: string;
  chemistry_type: string;
  variant?: string;
  description?: string;
  pressure_range_pa: { min: number; max: number };
  temperature_range_c: { min: number; max: number };
  capabilities: Record<string, any>;
  materials: string[];
  instrument_id?: string;
  is_active?: boolean;
  created_at: string;
  updated_at: string;
  created_by: string;
}

export interface CVDRecipe {
  id: string;
  name: string;
  description?: string;
  process_mode_id: string;
  org_id: string;
  temperature_profile: Record<string, any>;
  gas_flows: Record<string, any>;
  pressure_setpoints: Record<string, any>;
  plasma_settings?: Record<string, any>;
  recipe_steps: Record<string, any>[];
  film_target: string;
  thickness_target_nm: number;
  uniformity_target_pct: number;
  tags: string[];
  version: number;
  status: string;
  is_active?: boolean;
  created_at: string;
  updated_at?: string | null;
  created_by_id: string;
  approved_by_id?: string | null;
  approval_date?: string | null;
  approval_rationale?: string | null;
  approved_revision?: string | null;
  process_mode?: CVDProcessMode;
}

export interface CVDRecipeReview {
  recipe: CVDRecipe;
  review_revision: string;
}

export interface CVDRecipeApproval {
  review_revision: string;
  rationale: string;
  confirm_simulation_only: true;
}

export interface CVDRun {
  id: string;
  cvd_recipe_id: string;
  process_mode_id: string;
  instrument_id: string;
  org_id: string;
  status: string;
  lot_id?: string;
  wafer_ids: string[];
  operator_id?: string;
  actual_temperature_c?: number;
  actual_pressure_pa?: number;
  actual_time_s?: number;
  run_number?: string;
  notes?: string;
  start_time?: string;
  end_time?: string;
  duration_seconds?: number;
  job_progress?: number;
  created_at: string;
  updated_at: string;
  recipe?: CVDRecipe;
  process_mode?: CVDProcessMode;
}

export interface CVDTelemetry {
  // Mirrors the real cvd_telemetry columns (audit alignment — the old
  // run_id/timestamp/temperatures shape described a two-generations-old ORM).
  id: string;
  cvd_run_id: string;
  ts: string;
  chamber_pressure_torr?: number | null;
  temperature_zones_c?: Record<string, number> | null;
  gas_flows_sccm?: Record<string, number> | null;
  rf_power_w?: number | null;
  rf_reflected_w?: number | null;
  dc_bias_v?: number | null;
  deposition_rate_nm_per_min?: number | null;
}

export interface CVDResult {
  id: string;
  run_id: string;
  wafer_id: string | null;
  film_material: string;
  source: "submitted" | "simulated" | "unspecified";
  adhesion_score?: number | null;
  adhesion_test_method?: string | null;
  thickness_nm?: number | null;
  thickness_std_nm?: number | null;
  uniformity_pct?: number | null;
  thickness_map?: Record<string, unknown> | null;
  refractive_index?: number | null;
  stress_mpa?: number | null;
  composition?: Record<string, number> | null;
  pass_fail?: boolean | null;
  defect_count?: number | null;
  vm_predicted_thickness_nm?: number | null;
  vm_confidence?: number | null;
  measurement_timestamp: string | null;
  created_at: string;
  updated_at?: string | null;
  run?: CVDRun;
}

export interface CVDOverviewRow {
  run_id: string;
  status: string;
  created_at: string;
  instrument_id: string;
  cvd_recipe_id: string;
  recipe: string | null;
  result_id: string | null;
  recorded_at: string | null;
  film_material: string | null;
  source: CVDResult["source"] | null;
  thickness: number | null;
  stress: number | null;
  adhesion: number | null;
  uniformity: number | null;
}

export interface CVDInstrument {
  id: string;
  name: string;
  vendor?: string | null;
  model?: string | null;
  status: string;
}

export interface CVDToolStatus {
  tool_id: string;
  state: string;
  instrument_status: string;
  current_run_id?: string | null;
  message?: string;
}

export interface SPCSeries {
  id: string;
  name: string;
  process_mode_id: string | null;
  instrument_id: string | null;
  org_id: string;
  metric_name: string;
  chart_type: "individual";
  ucl: number | null;
  lcl: number | null;
  center_line: number | null;
  usl: number | null;
  lsl: number | null;
  point_count: number;
  violation_count: number;
  cp: number | null;
  cpk: number | null;
  created_at: string;
  updated_at: string | null;
}

export interface SPCPoint {
  id: string;
  series_id: string;
  run_id?: string | null;
  timestamp: string;
  value: number;
  out_of_control: boolean;
  violation_rules: string[];
  created_at?: string | null;
}

// Query parameters
export interface ProcessModeQuery {
  org_id?: string;
  pressure_mode?: string;
  energy_mode?: string;
  is_active?: boolean;
  skip?: number;
  limit?: number;
}

export interface RecipeQuery {
  org_id?: string;
  process_mode_id?: string;
  is_active?: boolean;
  is_baseline?: boolean;
  is_golden?: boolean;
  search?: string;
  tags?: string[];
  skip?: number;
  limit?: number;
}

export interface RunQuery {
  org_id?: string;
  process_mode_id?: string;
  cvd_recipe_id?: string;
  instrument_id?: string;
  status?: string;
  lot_id?: string;
  start_date?: string;
  end_date?: string;
  skip?: number;
  limit?: number;
  sort_by?: string;
  sort_desc?: boolean;
}

// ============================================================================
// API Client Class
// ============================================================================

class CVDAPIClient {
  private baseURL: string;

  constructor(baseURL: string = API_BASE_URL) {
    this.baseURL = baseURL;
  }

  private async request<T>(
    endpoint: string,
    options?: RequestInit,
  ): Promise<T> {
    const url = `${this.baseURL}${endpoint}`;

    const token = isBrowser ? getAccessToken() : "";
    const response = await fetch(url, {
      cache: "no-store",
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...options?.headers,
      },
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(
        typeof error?.detail === "string"
          ? error.detail
          : `HTTP ${response.status}: ${response.statusText}`,
      );
    }

    return response.json();
  }

  // ========================================================================
  // Process Modes
  // ========================================================================

  async getProcessModes(params?: ProcessModeQuery): Promise<CVDProcessMode[]> {
    const queryString = new URLSearchParams(
      params as Record<string, string>,
    ).toString();
    return this.request<CVDProcessMode[]>(
      `/cvd/process-modes${queryString ? `?${queryString}` : ""}`,
    );
  }

  async getProcessMode(id: string): Promise<CVDProcessMode> {
    return this.request<CVDProcessMode>(`/cvd/process-modes/${id}`);
  }

  async createProcessMode(
    data: Partial<CVDProcessMode>,
  ): Promise<CVDProcessMode> {
    return this.request<CVDProcessMode>("/cvd/process-modes", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  async updateProcessMode(
    id: string,
    data: Partial<CVDProcessMode>,
  ): Promise<CVDProcessMode> {
    return this.request<CVDProcessMode>(`/cvd/process-modes/${id}`, {
      method: "PATCH",
      body: JSON.stringify(data),
    });
  }

  // ========================================================================
  // Recipes
  // ========================================================================

  async getRecipes(params?: RecipeQuery): Promise<CVDRecipe[]> {
    const queryString = new URLSearchParams(
      params as Record<string, string>,
    ).toString();
    return this.request<CVDRecipe[]>(
      `/cvd/recipes${queryString ? `?${queryString}` : ""}`,
    );
  }

  async getRecipe(id: string): Promise<CVDRecipe> {
    return this.request<CVDRecipe>(`/cvd/recipes/${id}`);
  }

  async getRecipeReview(
    id: string,
    signal?: AbortSignal,
  ): Promise<CVDRecipeReview> {
    return this.request<CVDRecipeReview>(
      `/cvd/recipes/${encodeURIComponent(id)}/review`,
      { signal },
    );
  }

  async approveRecipe(
    id: string,
    decision: CVDRecipeApproval,
  ): Promise<CVDRecipe> {
    return this.request<CVDRecipe>(
      `/cvd/recipes/${encodeURIComponent(id)}/approve`,
      { method: "POST", body: JSON.stringify(decision) },
    );
  }

  async createRecipe(data: Partial<CVDRecipe>): Promise<CVDRecipe> {
    return this.request<CVDRecipe>("/cvd/recipes", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  async updateRecipe(id: string, data: Partial<CVDRecipe>): Promise<CVDRecipe> {
    return this.request<CVDRecipe>(`/cvd/recipes/${id}`, {
      method: "PATCH",
      body: JSON.stringify(data),
    });
  }

  // ========================================================================
  // Runs
  // ========================================================================

  async getRuns(params?: RunQuery): Promise<CVDRun[]> {
    const queryString = new URLSearchParams(
      params as Record<string, string>,
    ).toString();
    return this.request<CVDRun[]>(
      `/cvd/runs${queryString ? `?${queryString}` : ""}`,
    );
  }

  async getRun(id: string): Promise<CVDRun> {
    return this.request<CVDRun>(`/cvd/runs/${encodeURIComponent(id)}`);
  }

  async createRun(data: Partial<CVDRun>): Promise<CVDRun> {
    return this.request<CVDRun>("/cvd/runs", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  async updateRun(
    id: string,
    data: Partial<
      Pick<
        CVDRun,
        | "notes"
        | "actual_temperature_c"
        | "actual_pressure_pa"
        | "actual_time_s"
      >
    >,
  ): Promise<CVDRun> {
    return this.request<CVDRun>(`/cvd/runs/${id}`, {
      method: "PATCH",
      body: JSON.stringify(data),
    });
  }

  async createBatchRuns(data: {
    cvd_recipe_id: string;
    process_mode_id: string;
    instrument_id: string;
    org_id: string;
    lot_id: string;
    wafer_ids: string[];
    operator_id?: string;
  }): Promise<{
    run_ids: string[];
    lot_id: string;
    total_runs: number;
    status: string;
  }> {
    return this.request("/cvd/runs/batch", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  // ========================================================================
  // Telemetry
  // ========================================================================

  async getTelemetryForRun(
    runId: string,
    params?: {
      start_time?: string;
      end_time?: string;
      skip?: number;
      limit?: number;
    },
  ): Promise<CVDTelemetry[]> {
    const queryString = new URLSearchParams(
      params as Record<string, string>,
    ).toString();
    return this.request<CVDTelemetry[]>(
      `/cvd/telemetry/run/${runId}${queryString ? `?${queryString}` : ""}`,
    );
  }

  async createTelemetry(data: Partial<CVDTelemetry>): Promise<CVDTelemetry> {
    return this.request<CVDTelemetry>("/cvd/telemetry", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  async createTelemetryBulk(data: {
    run_id: string;
    data_points: Partial<CVDTelemetry>[];
  }): Promise<{ status: string; count: number }> {
    return this.request("/cvd/telemetry/bulk", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  // Direct analysis endpoint or WS-aware ingress. The Next HTTP proxy does not upgrade.
  connectTelemetryStream(runId: string): WebSocket {
    const token = getAccessToken();
    if (!token) throw Error("Sign in to read telemetry.");
    const base = process.env.NEXT_PUBLIC_ANALYSIS_WS_URL || this.baseURL;
    const url = new URL(
      `${base.replace(/\/$/, "")}/cvd/ws/telemetry/${encodeURIComponent(runId)}`,
      window.location.origin,
    );
    url.protocol = ["https:", "wss:"].includes(url.protocol) ? "wss:" : "ws:";
    return new WebSocket(url.toString(), [
      "spectra.telemetry.v1",
      `bearer.${token}`,
    ]);
  }

  // ========================================================================
  // Results
  // ========================================================================

  async getOverview(): Promise<CVDOverviewRow[]> {
    return this.request<CVDOverviewRow[]>("/cvd/overview");
  }

  async getResult(id: string): Promise<CVDResult> {
    return this.request<CVDResult>(`/cvd/results/${encodeURIComponent(id)}`);
  }

  async getResultsForRun(runId: string): Promise<CVDResult[]> {
    return this.request<CVDResult[]>(
      `/cvd/results/run/${encodeURIComponent(runId)}`,
    );
  }

  async createResult(data: Partial<CVDResult>): Promise<CVDResult> {
    return this.request<CVDResult>("/cvd/results", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  // ========================================================================
  // SPC
  // ========================================================================

  async getSPCSeries(params?: {
    org_id?: string;
    process_mode_id?: string;
    cvd_recipe_id?: string;
    metric_name?: string;
  }): Promise<SPCSeries[]> {
    const query = new URLSearchParams();
    for (const [key, value] of Object.entries(params ?? {})) {
      if (value && key !== "org_id") query.set(key, value);
    }
    return this.request<SPCSeries[]>(`/cvd/spc/series?${query}`);
  }

  async createSPCSeries(data: Partial<SPCSeries>): Promise<SPCSeries> {
    return this.request<SPCSeries>("/cvd/spc/series", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  async getSPCPoints(
    seriesId: string,
    limit?: number,
    recipeId?: string,
  ): Promise<SPCPoint[]> {
    const query = new URLSearchParams();
    if (limit != null) query.set("limit", String(limit));
    if (recipeId) query.set("cvd_recipe_id", recipeId);
    return this.request<SPCPoint[]>(
      `/cvd/spc/points/${encodeURIComponent(seriesId)}?${query}`,
    );
  }

  async createSPCPoint(data: Partial<SPCPoint>): Promise<SPCPoint> {
    return this.request<SPCPoint>("/cvd/spc/points", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  // ========================================================================
  // Analytics
  // ========================================================================

  async getAnalytics(data: {
    metric: string;
    aggregation?: string;
    org_id: string;
    process_mode_id?: string;
    cvd_recipe_id?: string;
    instrument_id?: string;
    start_date: string;
    end_date: string;
    group_by?: string[];
    time_bin?: string;
  }): Promise<{
    metric: string;
    aggregation: string;
    data: any[];
    summary: Record<string, any>;
  }> {
    return this.request("/cvd/analytics", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  // ========================================================================
  // Health Check
  // ========================================================================

  async healthCheck(): Promise<{
    status: string;
    service: string;
    timestamp: string;
  }> {
    return this.request("/cvd/health");
  }

  // ========================================================================
  // Tool Status
  // ========================================================================

  async getInstruments(): Promise<CVDInstrument[]> {
    return this.request("/cvd/instruments");
  }

  async getToolStatus(toolId: string): Promise<CVDToolStatus> {
    return this.request(`/cvd/tools/${encodeURIComponent(toolId)}/status`);
  }
}

// Export singleton instance
export const cvdApi = new CVDAPIClient();

// Export class for custom instances
export { CVDAPIClient };

// Aggregate stats consumed by the CVD MES dashboard card.
export interface CVDDashboard {
  process_modes: number;
  total_recipes: number;
  total_runs: number;
  draft_recipes: number;
  approved_recipes: number;
  queued_runs: number;
  running_runs: number;
  completed_runs: number;
  failed_runs: number;
  completion_rate: number | null;
}
