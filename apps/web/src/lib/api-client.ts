/**
 * SPECTRA-Lab API Client
 * Centralized API client for all backend services
 */

// In the browser, route process_control calls through the Next.js rewrite
// proxy (configured in next.config.js → /api/v1/equipment/* etc.) by using
// an empty base — that turns "${''}${endpoint}" into a same-origin relative
// URL, which Next forwards to localhost:8003. Hitting the absolute URL
// directly trips CORS because the browser origin (127.0.0.1:3011) doesn't
// match the backend (localhost:8003), and CORS isn't enabled on the API.
// On the server (SSR / build), keep the absolute URL so direct calls work.
const isBrowser = typeof window !== 'undefined'

const API_BASE_URLS = {
  analysis: isBrowser ? '' : process.env.NEXT_PUBLIC_ANALYSIS_API_URL || 'http://localhost:8001',
  // Same browser-relative pattern as process_control: in the browser, use an
  // empty base so LIMS calls go through the Next rewrite
  // (/api/v1/lims/* → :8002/api/*) instead of hitting :8002 directly and
  // tripping CORS. Absolute on the server for SSR/build.
  lims: isBrowser ? '' : process.env.NEXT_PUBLIC_LIMS_API_URL || 'http://localhost:8002',
  process_control: isBrowser
    ? ''
    : process.env.NEXT_PUBLIC_PROCESS_CONTROL_API_URL || 'http://localhost:8003',
  // Browser-relative analysis base for endpoints that DO have a Next rewrite
  // (e.g. /api/v1/runs). The legacy `analysis` base above is absolute, which
  // trips CORS from the browser; use this for proxy-routed analysis calls.
  analysis_proxy: isBrowser
    ? ''
    : process.env.NEXT_PUBLIC_ANALYSIS_API_URL || 'http://localhost:8001',
}

class APIError extends Error {
  constructor(public status: number, message: string) {
    super(message)
    this.name = 'APIError'
  }
}

// The Authorization header for the current session, read from the same
// localStorage key useAuthStore writes (`auth_tokens`). Returns an empty
// object on the server or when logged out, so unauthenticated/public
// endpoints still work. This is the browser half of the auth keystone:
// without it, every protected endpoint 401s no matter how good the backend
// auth is (the original cause of the dashboard's 401s).
export function getAccessToken(): string {
  if (typeof window === 'undefined') return ''
  const raw = window.localStorage.getItem('auth_tokens')
  if (!raw) return ''
  try {
    return JSON.parse(raw)?.access_token ?? ''
  } catch {
    return ''
  }
}

export function authHeader(): Record<string, string> {
  const token = getAccessToken()
  return token ? { Authorization: `Bearer ${token}` } : {}
}

// On a 401 from any call, the session is dead (expired/invalid/revoked
// token). Clear it and bounce to /login so the user re-authenticates,
// mirroring the behavior in lib/api.ts. Guarded to the browser.
function handleUnauthorized(): void {
  if (typeof window === 'undefined') return
  window.localStorage.removeItem('auth_tokens')
  window.localStorage.removeItem('auth_user')
  if (window.location.pathname !== '/login') {
    window.location.href = '/login'
  }
}

async function fetchAPI<T>(
  service: keyof typeof API_BASE_URLS,
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE_URLS[service]}${endpoint}`

  try {
    const response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...authHeader(),
        ...options.headers,
      },
    })

    if (!response.ok) {
      if (response.status === 401) {
        handleUnauthorized()
      }
      throw new APIError(
        response.status,
        `API request failed: ${response.statusText}`
      )
    }

    return await response.json()
  } catch (error) {
    if (error instanceof APIError) throw error
    throw new Error(`Network error: ${error instanceof Error ? error.message : 'Unknown error'}`)
  }
}

// ==================== Analysis Service API ====================

export const analysisAPI = {
  // Health check
  health: () => fetchAPI('analysis', '/health'),

  // Four-Point Probe
  fourPointProbe: {
    measure: (data: {
      voltage: number
      current: number
      probe_spacing?: number
      sample_thickness?: number
      temperature?: number
    }) => fetchAPI('analysis', '/api/electrical/four-point-probe/measure', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // Hall Effect
  hallEffect: {
    measure: (data: {
      magnetic_field: number
      hall_voltage: number
      current: number
      sample_thickness: number
      sample_type?: string
    }) => fetchAPI('analysis', '/api/electrical/hall-effect/measure', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // UV-Vis-NIR
  uvVisNIR: {
    analyze: (data: {
      wavelengths: number[]
      intensities: number[]
      measurement_type?: string
    }) => fetchAPI('analysis', '/api/optical/uv-vis-nir/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // SPC
  spc: {
    analyze: (data: {
      data: Array<{ timestamp: string; value: number; sample_id?: string }>
      chart_type?: string
      target?: number
      ucl?: number
      lcl?: number
    }) => fetchAPI('analysis', '/api/spc/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // Machine Learning / Virtual Metrology
  ml: {
    predict: (data: {
      process_parameters: Record<string, number>
      equipment_data: Record<string, number>
      target_metric: string
    }) => fetchAPI('analysis', '/api/ml/virtual-metrology/predict', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // Get status
  status: () => fetchAPI('analysis', '/api/status'),
}

// ==================== Runs API (Analysis service, proxy-routed) ====================

/** A run/experiment execution as returned by GET /api/v1/runs/
 *  (services/analysis/app/api/runs.py:RunResponse). */
export interface RunSummary {
  id: string
  organization_id: string
  instrument_id: string
  sample_id: string | null
  recipe_id: string | null
  method: string
  status: string
  created_by: string
  started_at: string | null
  finished_at: string | null
  blocked_reason: string | null
  log_uri: string | null
  created_at: string
  updated_at: string | null
}

export const runsAPI = {
  // Slashless collection root + explicit next.config rewrite → :8001/api/v1/runs/
  // (the backend @router.get("/") 307-redirects the slashless form to an
  // absolute cross-origin URL the browser can't follow — same fix as the LIMS
  // collection roots).
  list: (params?: { status_filter?: string; instrument_id?: string; limit?: number }) => {
    const query = new URLSearchParams(params as Record<string, string>).toString()
    return fetchAPI<RunSummary[]>('analysis_proxy', `/api/v1/runs${query ? `?${query}` : ''}`)
  },
  get: (runId: string) => fetchAPI<RunSummary>('analysis_proxy', `/api/v1/runs/${runId}`),
}

/** A job as returned by the process_control orchestrator
 *  (services/process_control/app/routers/jobs.py:JobStatusResponse). */
export interface ProcessJob {
  job_id: string
  run_id: string
  job_type: string // ion_implant | rtp | simulation | calibration
  status: string // queued | running | completed | failed | cancelled | retrying
  progress: number // 0–100
  current_step: string
  created_at: string
  started_at: string | null
  completed_at: string | null
  duration_seconds: number | null
  error_message: string | null
  retry_count: number
  logs_uri: string | null
  artifacts: Array<Record<string, string>>
  metadata: Record<string, unknown>
}

/** Paginated job list (JobListResponse). */
export interface ProcessJobList {
  jobs: ProcessJob[]
  total: number
  page: number
  page_size: number
  has_more: boolean
}

/**
 * Cross-cutting job orchestration. Backend: process_control /api/jobs.
 * These are REAL orchestrator jobs (ion/rtp/etc.); the store is per-process,
 * so an idle orchestrator returns an empty list (honest, not fabricated).
 */
export const jobsAPI = {
  list: (params?: { job_type?: string; status?: string; page?: number; page_size?: number }) => {
    const query = new URLSearchParams(
      Object.fromEntries(
        Object.entries(params ?? {}).filter(([, v]) => v !== undefined && v !== '').map(([k, v]) => [k, String(v)]),
      ),
    ).toString()
    return fetchAPI<ProcessJobList>('process_control', `/api/jobs${query ? `?${query}` : ''}`)
  },
  get: (jobId: string) => fetchAPI<ProcessJob>('process_control', `/api/jobs/${jobId}`),
  cancel: (jobId: string) =>
    fetchAPI<{ job_id: string; status: string; message: string }>(
      'process_control',
      `/api/jobs/${jobId}/cancel`,
      { method: 'POST' },
    ),
}

/** An analysis result as returned by GET /api/v1/results/
 *  (services/analysis/app/api/results.py:ResultResponse). */
export interface ResultSummary {
  id: string
  organization_id: string
  run_id: string
  result_type: string
  metrics: Record<string, number | string | boolean | null>
  arrays_uri: string | null
  images_uri: string | null
  artifacts_uri: string | null
  report_uri: string | null
  created_at: string
  updated_at: string | null
}

/** A VM model as listed by GET /api/v1/explainability/available-models
 *  (reads the real VMModelRegistry — services/analysis/app/ml/vm/model_registry.py). */
export interface VMModelInfo {
  model_id: string
  name: string
  version: string
  model_type: string
  status: string
  target_variable: string
  metrics: Record<string, number> | null
}

export const vmRegistryAPI = {
  // Unauthenticated registry read, proxy-relative via the explainability rewrite.
  list: () =>
    fetchAPI<{ models: VMModelInfo[]; total: number; message: string | null }>(
      'analysis_proxy',
      '/api/v1/explainability/available-models'
    ),
}

/** A FAIR package as returned by POST /api/v1/fair/export. */
export interface FAIRPackage {
  dataset_id: string
  title: string
  json_ld: Record<string, unknown>
  ro_crate: Record<string, unknown>
  datacite_xml: string
  checksum_sha256: string
  license: string
}

export const fairAPI = {
  // Real FAIR package (JSON-LD/RO-Crate/DataCite/checksum) from dataset metadata.
  exportPackage: (data: {
    title: string
    description: string
    creators: string[]
    organization?: string
    process_type?: string
    wafer_id?: string
    lot_id?: string
    recipe_id?: string
  }) =>
    fetchAPI<FAIRPackage>('analysis_proxy', '/api/v1/fair/export', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
}

export const resultsAPI = {
  list: (params?: { run_id?: string; result_type?: string; limit?: number }) => {
    const query = new URLSearchParams(params as Record<string, string>).toString()
    return fetchAPI<ResultSummary[]>('analysis_proxy', `/api/v1/results${query ? `?${query}` : ''}`)
  },
  get: (resultId: string) =>
    fetchAPI<ResultSummary>('analysis_proxy', `/api/v1/results/${resultId}`),
}

// ==================== Optical Spectroscopy API (Analysis, real DSP) ============

export interface SpectralPeak {
  x: number
  height: number
  prominence: number
  fwhm: number
}

export interface UVVisResult {
  signal_type: string
  absorbance: number[]
  peaks: SpectralPeak[]
  peak_count: number
  lambda_max_nm: number | null
  band_gap: { band_gap_ev: number; transition: string; n: number } | null
  summary: Record<string, number>
}

export interface PeakSpectrumResult {
  kind: string
  x_label: string
  baseline_corrected: number[]
  peaks: SpectralPeak[]
  peak_count: number
  summary: Record<string, number>
}

export interface PLPeak extends SpectralPeak {
  energy_ev: number | null
}

export interface PLResult extends Omit<PeakSpectrumResult, 'peaks'> {
  peaks: PLPeak[]
  dominant_peak_nm: number | null
  dominant_emission_energy_ev: number | null
}

export const opticalAPI = {
  // Real spectroscopy DSP (services/analysis/app/methods/optical/spectroscopy.py),
  // proxy-relative + unauthenticated (compute endpoint).
  analyzeUvVis: (data: {
    wavelength_nm: number[]
    signal: number[]
    signal_type?: string
    compute_band_gap?: boolean
    transition?: string
  }) =>
    fetchAPI<UVVisResult>('analysis_proxy', '/api/v1/optical/uv-vis/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzeFtir: (data: { x: number[]; intensity: number[] }) =>
    fetchAPI<PeakSpectrumResult>('analysis_proxy', '/api/v1/optical/ftir/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzeRaman: (data: { x: number[]; intensity: number[] }) =>
    fetchAPI<PeakSpectrumResult>('analysis_proxy', '/api/v1/optical/raman/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  // Photoluminescence: emission peaks + per-peak energy (E=hc/λ).
  analyzePl: (data: { wavelength_nm: number[]; intensity: number[] }) =>
    fetchAPI<PLResult>('analysis_proxy', '/api/v1/optical/pl/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  // Ellipsometry: pseudo-dielectric function + pseudo n,k from Ψ/Δ.
  analyzeEllipsometry: (data: {
    psi_deg: number[]
    delta_deg: number[]
    angle_of_incidence_deg: number
    wavelength_nm?: number[]
  }) =>
    fetchAPI<EllipsometryResult>('analysis_proxy', '/api/v1/optical/ellipsometry/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // Multilayer n/k/thickness regression (Phase 6.5) — backend:
  // services/analysis/app/api/v1/optical/routers.py /ellipsometry/fit
  fitEllipsometry: (data: {
    psi_deg: number[]
    delta_deg: number[]
    wavelength_nm: number[]
    angle_of_incidence_deg: number
    layers: Array<{
      thickness_nm?: number
      cauchy_a?: number
      cauchy_b_um2?: number
      k?: number
      fit_thickness?: boolean
      fit_n?: boolean
      fit_k?: boolean
    }>
    substrate: { n: number | number[]; k?: number | number[] }
  }) =>
    fetchAPI<{
      success: boolean
      layers: Array<{ thickness_nm: number; cauchy_a: number; cauchy_b_um2: number; k: number }>
      rmse_psi_deg: number
      rmse_delta_deg: number
      model_psi_deg: number[]
      model_delta_deg: number[]
      wavelength_nm: number[]
      n_iterations: number
      n_free_parameters: number
    }>('analysis_proxy', '/api/v1/optical/ellipsometry/fit', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
}

export interface EllipsometryResult {
  angle_of_incidence_deg: number
  wavelength_nm: number[] | null
  eps1: number[]
  eps2: number[]
  n: number[]
  k: number[]
  n_points: number
  summary: { eps1_mean: number; eps2_mean: number; n_mean: number; k_mean: number }
}

// ==================== Structural Analysis API (XRD, real crystallography) ======

export interface XRDPeak {
  two_theta: number
  d_spacing: number
  intensity: number
  fwhm: number
  area: number
}

export interface XRDResult {
  wavelength_angstrom: number
  peaks: XRDPeak[]
  peak_count: number
  crystallite_size_nm: {
    mean_size: number
    std_size: number
    min_size?: number
    max_size?: number
    sizes?: number[]
  }
  summary: Record<string, number>
}

export interface RoughnessResult {
  ra: number
  rq: number
  rt_peak_to_valley: number
  rz_ten_point: number
  skewness_rsk: number
  kurtosis_rku: number
  mean_height: number
  n_points: number
}

export const structuralAPI = {
  // Real XRD: scipy peak detection + Bragg d-spacing + Scherrer crystallite size.
  analyzeXrd: (data: {
    two_theta: number[]
    intensity: number[]
    wavelength_angstrom?: number
    prominence?: number
  }) =>
    fetchAPI<XRDResult>('analysis_proxy', '/api/v1/structural/xrd/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  // Real ISO-4287 surface roughness (Ra/Rq/Rz) from a 1-D profile.
  analyzeRoughness: (data: { profile: number[] }) =>
    fetchAPI<RoughnessResult>('analysis_proxy', '/api/v1/structural/roughness/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
}

// ==================== Electrical Transport API (Hall + 4-point probe) =========

export interface FourPointProbeResult {
  sheet_resistance_ohm_sq: number
  resistivity_ohm_cm: number | null
  conductivity_s_cm: number | null
  geometric_factor: number
  method: string
}

export interface HallResult {
  hall_coefficient_cm3_C: number
  carrier_type: string
  carrier_concentration_cm3: number
  sheet_carrier_density_cm2: number
  hall_mobility_cm2_Vs: number | null
  resistivity_ohm_cm: number | null
}

export interface SolarCellResult {
  voc_v: number
  voc_measured: boolean
  isc_a: number
  v_mp_v: number
  i_mp_a: number
  p_max_w: number
  fill_factor: number | null
  fill_factor_percent: number | null
  efficiency: number | null
  efficiency_percent: number | null
  irradiance_w_cm2: number
}

export interface PCDResult {
  effective_lifetime_us: number
  effective_lifetime_s: number
  decay_rate_per_s: number
  r_squared: number
  peak_time_s: number
  fit_points: number
  baseline_subtracted: number
}

export interface EBICResult {
  diffusion_length_um: number
  junction_position_um: number
  r_squared: number
  fit_points: number
  baseline_subtracted: number
}

export interface DLTSResult {
  trap_energy_ev: number
  capture_cross_section_cm2: number
  arrhenius_slope: number
  arrhenius_intercept: number
  r_squared: number
  gamma_cm2_s_k2: number
  n_points: number
}

export const electricalAPI = {
  // Real transport physics (services/analysis/app/methods/electrical/transport.py),
  // proxy-relative via the existing /api/v1/electrical rewrite. Unauthenticated.
  analyzeFourPointProbe: (data: {
    voltage_v: number
    current_a: number
    thickness_cm?: number | null
  }) =>
    fetchAPI<FourPointProbeResult>('analysis_proxy', '/api/v1/electrical/four-point-probe/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzeHall: (data: {
    hall_voltage_v: number
    current_a: number
    magnetic_field_t: number
    thickness_cm: number
    resistivity_ohm_cm?: number | null
    sheet_resistance_ohm_sq?: number | null
  }) =>
    fetchAPI<HallResult>('analysis_proxy', '/api/v1/electrical/hall/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzeSolarCell: (data: {
    voltage: number[]
    current: number[]
    cell_area_cm2?: number | null
    irradiance_w_cm2?: number
  }) =>
    fetchAPI<SolarCellResult>('analysis_proxy', '/api/v1/electrical/solar-cell/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzePcd: (data: { time_s: number[]; signal: number[]; fit_floor_fraction?: number }) =>
    fetchAPI<PCDResult>('analysis_proxy', '/api/v1/electrical/pcd/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzeDlts: (data: {
    temperatures_k: number[]
    emission_rates_per_s: number[]
    gamma_cm2_s_k2?: number
  }) =>
    fetchAPI<DLTSResult>('analysis_proxy', '/api/v1/electrical/dlts/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  analyzeEbic: (data: { distance_um: number[]; current: number[]; fit_floor_fraction?: number }) =>
    fetchAPI<EBICResult>('analysis_proxy', '/api/v1/electrical/ebic/analyze', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
}

// ==================== LIMS Service API ====================
//
// All paths are proxy-relative `/api/v1/lims/*` (rewritten to :8002/api/* by
// next.config.js) and mirror the REAL backend shapes in services/lims/app/api/
// (samples.py / eln.py / sops.py).
//
// Collection roots are SLASHLESS here (`/api/v1/lims/sops`, not `.../sops/`).
// The FastAPI routers register `@router.get("/")`, so the backend canonical is
// `/api/sops/` (with slash) and the slashless form 307-redirects to it — with
// an ABSOLUTE cross-origin Location (http://localhost:8002/...), which the
// browser can't follow (auth stripped + CORS). And Next 308-redirects a
// trailing slash the other way. Both break the proxy chain. The fix lives in
// next.config.js: explicit per-collection rewrites map the slashless root
// straight to the backend's slash path (`/api/v1/lims/sops` → `:8002/api/sops/`),
// so there is NO redirect hop. Item paths (`/api/v1/lims/sops/{id}`) fall
// through the generic lims rewrite and match the backend's slashless item route.

/** A LIMS sample as returned by GET /api/samples/ (services/lims/app/api/samples.py:SampleResponse). */
export interface LimsSample {
  id: string
  name: string
  material_type: string | null
  material_id: string | null
  lot_code: string | null
  barcode: string | null
  location: string | null
  extra_metadata: Record<string, unknown> | null
  organization_id: string
  is_deleted: boolean
  created_at: string
  updated_at: string | null
}

/** An ELN entry as returned by GET /api/eln/ (services/lims/app/api/eln.py:ELNEntryResponse). */
export interface ElnEntry {
  id: string
  title: string
  body_markdown: string
  linked_entities: Record<string, unknown> | null
  organization_id: string
  author_id: string | null
  signed: boolean
  signed_at: string | null
  created_at: string
  updated_at: string | null
}

/** An SOP as returned by GET /api/sops/ (services/lims/app/api/sops.py:SOPResponse). */
export interface Sop {
  id: string
  number: string
  title: string
  version: string
  body_md_uri: string
  hazard_level: string
  organization_id: string
  created_at: string
  updated_at: string | null
}

export const limsAPI = {
  // Health check
  health: () => fetchAPI('lims', '/health'),

  // Global cross-entity search (Phase 6.1) — backend:
  // services/lims/app/api/search.py. Backs the header ⌘K palette.
  search: (q: string, limitPerType = 5) =>
    fetchAPI<{
      query: string
      results: Array<{
        type: 'sample' | 'eln' | 'sop' | 'equipment' | 'recipe' | 'run'
        id: string
        title: string
        subtitle?: string | null
        url: string
      }>
      total: number
    }>(
      'lims',
      `/api/v1/lims/search?q=${encodeURIComponent(q)}&limit_per_type=${limitPerType}`
    ),

  // Notifications (Phase 6.2) — backend: services/lims/app/api/notifications.py
  notifications: {
    list: (params?: { limit?: number; unread_only?: boolean }) => {
      const query = new URLSearchParams(
        Object.entries(params ?? {}).map(([k, v]) => [k, String(v)])
      ).toString()
      return fetchAPI<{
        notifications: Array<{
          id: string
          type: string
          severity: 'info' | 'success' | 'warning'
          title: string
          message?: string | null
          entity_type?: string | null
          entity_id?: string | null
          read_at?: string | null
          created_at: string
        }>
        unread_count: number
      }>('lims', `/api/v1/lims/notifications${query ? `?${query}` : ''}`)
    },
    markRead: (id: string) =>
      fetchAPI('lims', `/api/v1/lims/notifications/${id}/read`, { method: 'POST' }),
    markAllRead: () =>
      fetchAPI<{ marked_read: number }>('lims', '/api/v1/lims/notifications/read-all', {
        method: 'POST',
      }),
  },

  // Sample Management — backend: services/lims/app/api/samples.py
  samples: {
    create: (data: {
      name: string
      material_type?: string
      location?: string
      lot_code?: string
      barcode?: string
    }) =>
      fetchAPI<LimsSample>('lims', '/api/v1/lims/samples', {
        method: 'POST',
        body: JSON.stringify(data),
      }),
    list: (params?: { material_type?: string; barcode?: string; location?: string }) => {
      const query = new URLSearchParams(params as Record<string, string>).toString()
      return fetchAPI<LimsSample[]>('lims', `/api/v1/lims/samples${query ? `?${query}` : ''}`)
    },
    get: (sampleId: string) => fetchAPI<LimsSample>('lims', `/api/v1/lims/samples/${sampleId}`),
    update: (sampleId: string, data: Record<string, unknown>) =>
      fetchAPI<LimsSample>('lims', `/api/v1/lims/samples/${sampleId}`, {
        method: 'PUT',
        body: JSON.stringify(data),
      }),
  },

  // Electronic Lab Notebook — backend: services/lims/app/api/eln.py (prefix /api/eln)
  eln: {
    create: (data: { title: string; body_markdown: string; linked_entities?: Record<string, unknown> }) =>
      fetchAPI<ElnEntry>('lims', '/api/v1/lims/eln', {
        method: 'POST',
        body: JSON.stringify(data),
      }),
    list: () => fetchAPI<ElnEntry[]>('lims', '/api/v1/lims/eln'),
    get: (entryId: string) => fetchAPI<ElnEntry>('lims', `/api/v1/lims/eln/${entryId}`),
    /** POST /api/eln/{entry_id}/sign — apply a 21 CFR Part 11 e-signature. */
    sign: (entryId: string, data: { method?: string; signature_blob_uri?: string }) =>
      fetchAPI<ElnEntry>('lims', `/api/v1/lims/eln/${entryId}/sign`, {
        method: 'POST',
        body: JSON.stringify(data),
      }),
  },

  // SOPs — backend: services/lims/app/api/sops.py
  sops: {
    create: (data: {
      number: string
      title: string
      version: string
      body_md_uri: string
      hazard_level?: string
    }) =>
      fetchAPI<Sop>('lims', '/api/v1/lims/sops', {
        method: 'POST',
        body: JSON.stringify(data),
      }),
    list: () => fetchAPI<Sop[]>('lims', '/api/v1/lims/sops'),
    get: (sopId: string) => fetchAPI<Sop>('lims', `/api/v1/lims/sops/${sopId}`),
  },

  // Users & roles directory (org-scoped). Backend: services/lims/app/api/users.py
  users: {
    list: () => fetchAPI<LimsUser[]>('lims', '/api/v1/lims/users'),
    // Phase 7b: admin-only. Create = invite (backend emails the
    // set-password link); update covers name/role/is_active.
    create: (data: { email: string; name: string; role: string }) =>
      fetchAPI<LimsUser>('lims', '/api/v1/lims/users', {
        method: 'POST',
        body: JSON.stringify(data),
      }),
    update: (
      userId: string,
      data: { name?: string; role?: string; is_active?: boolean }
    ) =>
      fetchAPI<LimsUser>('lims', `/api/v1/lims/users/${userId}`, {
        method: 'PATCH',
        body: JSON.stringify(data),
      }),
  },

  // 21 CFR Part 11 e-signature ledger. Backend: services/lims/app/api/signatures.py
  signatures: {
    list: () => fetchAPI<LimsSignature[]>('lims', '/api/v1/lims/signatures'),
  },

  // Chain of custody. Backend: services/lims/app/api/custody.py
  custody: {
    list: (params?: { sample_id?: string }) => {
      const q = new URLSearchParams(params as Record<string, string>).toString()
      return fetchAPI<LimsCustodyEvent[]>('lims', `/api/v1/lims/custody${q ? `?${q}` : ''}`)
    },
    create: (data: {
      sample_id: string
      to_user: string
      from_user?: string
      location?: string
      note?: string
    }) =>
      fetchAPI<LimsCustodyEvent>('lims', '/api/v1/lims/custody', {
        method: 'POST',
        body: JSON.stringify(data),
      }),
  },

  // On-demand report generation. Backend: services/lims/app/api/reports.py
  reports: {
    /** Catalog of report types this service can generate. */
    types: () => fetchAPI<LimsReportType[]>('lims', '/api/v1/lims/reports/types'),
    /**
     * POST /api/reports/generate — the backend streams a real PDF/CSV built from
     * the caller's org-scoped data. fetchAPI assumes JSON, so this issues the
     * request directly to handle the binary body and trigger a browser download.
     * Resolves to the downloaded filename.
     */
    generate: async (body: {
      report_type: string
      format: 'pdf' | 'csv'
      date_from?: string
      date_to?: string
    }): Promise<string> => {
      const res = await fetch(`${API_BASE_URLS.lims}/api/v1/lims/reports/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeader() },
        body: JSON.stringify(body),
      })
      if (!res.ok) {
        if (res.status === 401) handleUnauthorized()
        let detail = `Report generation failed (${res.status})`
        try {
          const j = await res.json()
          detail = j?.detail ?? detail
        } catch {
          /* non-JSON error body */
        }
        throw new APIError(res.status, detail)
      }
      const blob = await res.blob()
      const cd = res.headers.get('Content-Disposition') || ''
      const match = cd.match(/filename="?([^"]+)"?/)
      const filename = match?.[1] || `${body.report_type}.${body.format}`
      if (typeof window !== 'undefined') {
        const url = window.URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = filename
        document.body.appendChild(a)
        a.click()
        a.remove()
        window.URL.revokeObjectURL(url)
      }
      return filename
    },
  },

  // Get status
  status: () => fetchAPI('lims', '/api/status'),
}

/** A report type as returned by GET /api/reports/types (services/lims/app/api/reports.py). */
export interface LimsReportType {
  key: string
  label: string
  description: string
  formats: string[]
}

/** A user as returned by GET /api/users/ (services/lims/app/api/users.py). */
export interface LimsUser {
  id: string
  organization_id: string
  email: string
  name: string
  role: string
  is_active: boolean
  last_login: string | null
  created_at: string
}

/** A chain-of-custody event (services/lims/app/api/custody.py). */
export interface LimsCustodyEvent {
  id: string
  organization_id: string
  sample_id: string
  sample_name: string | null
  from_user: string | null
  to_user: string
  location: string | null
  note: string | null
  created_at: string
}

/** An e-signature as returned by GET /api/signatures/ (services/lims/app/api/signatures.py). */
export interface LimsSignature {
  id: string
  organization_id: string
  entry_id: string
  entry_title: string | null
  signer_id: string
  signer_name: string | null
  method: string
  signature_blob_uri: string | null
  signed_at: string
}

// ==================== Process Control API ====================
//
// SCPI benchtop-instrument surface (port 8003). Today covers the
// Keithley 2400 SourceMeter with I-V sweep; future drivers (2410,
// 34461A, B2900) extend the same endpoints with new instrument ids.

export interface InstrumentSummary {
  id: string
  kind: string
  has_visa_address: boolean
}

export interface ReadingPayload {
  voltage: number
  current: number
  resistance: number | null
  power: number
}

export interface SweepRequest {
  start_v: number
  stop_v: number
  steps: number
  settle_delay_s?: number
}

export interface SweepResponse {
  instrument_id: string
  readings: ReadingPayload[]
  duration_ms: number
  sweep_id: string | null
}

// DMM measurement request — mirrors MeasurementRequest in the
// process_control router (PR #25).
export type MeasureFunction =
  | 'VOLT:DC'
  | 'VOLT:AC'
  | 'CURR:DC'
  | 'CURR:AC'
  | 'RES'
  | 'FREQ'

export interface MeasurementRequest {
  function: MeasureFunction
  range_value?: number | null
  four_wire?: boolean
}

export interface MeasurementResponse {
  instrument_id: string
  function: string
  value: number
  unit: string
  duration_ms: number
  timestamp: string
}

// AFG source request — mirrors SourceRequest in the process_control
// router (PR #27).
export type Waveform = 'SIN' | 'SQU' | 'RAMP' | 'PULS' | 'DC' | 'NOIS' | 'USER'

export interface SourceRequest {
  waveform: Waveform
  frequency_hz: number
  amplitude: number
  offset_v?: number
  duty_cycle_percent?: number | null
  burst_cycles?: number | null
  duration_s?: number | null
}

export interface SourceResponse {
  instrument_id: string
  waveform: string
  frequency_hz: number
  amplitude: number
  offset_v: number
  duty_cycle_percent: number | null
  burst_cycles: number | null
  duration_ms: number
  output_left_on: boolean
  timestamp: string
}

// Equipment HTTP API types (PR #43) — mirror the Pydantic schemas in
// services/process_control/app/routers/equipment.py.
export interface EquipmentPayload {
  id: string
  name: string
  kind: string
  hsms_host: string
  hsms_port: number
  hsms_session_id: number
  hsms_role: string
  enabled: boolean
  description: string | null
  created_at: string | null
  updated_at: string | null
}

export interface EquipmentEventPayload {
  id: string
  equipment_id: string
  dataid: number
  ceid: number
  reports: Array<{ rptid: number; values: unknown[] }>
  occurred_at: string | null
}

export interface EquipmentAlarmPayload {
  id: string
  equipment_id: string
  alid: number
  alcd: number
  severity: number
  altx: string
  fired_at: string | null
  cleared_at: string | null
  is_active: boolean
}

export interface StoredSweep {
  id: string
  instrument_id: string
  status: 'completed' | 'failed'
  start_v: number
  stop_v: number
  steps: number
  settle_delay_s: number
  readings: ReadingPayload[]
  error_message: string | null
  duration_ms: number | null
  started_at: string | null
  completed_at: string | null
}

export const processControlAPI = {
  instruments: {
    /** GET /api/v1/instruments — list configured instruments. */
    list: () => fetchAPI<InstrumentSummary[]>('process_control', '/api/v1/instruments'),

    /** GET /api/v1/instruments/{id}/identity — *IDN? probe. */
    identity: (instrumentId: string) =>
      fetchAPI<{ instrument_id: string; identity: string }>(
        'process_control',
        `/api/v1/instruments/${instrumentId}/identity`,
      ),

    /** POST /api/v1/instruments/{id}/iv-sweep — run a voltage sweep. */
    ivSweep: (instrumentId: string, request: SweepRequest) =>
      fetchAPI<SweepResponse>(
        'process_control',
        `/api/v1/instruments/${instrumentId}/iv-sweep`,
        {
          method: 'POST',
          body: JSON.stringify(request),
        },
      ),

    /** GET /api/v1/instruments/iv-sweeps/{sweep_id} — fetch persisted sweep. */
    getSweep: (sweepId: string) =>
      fetchAPI<StoredSweep>(
        'process_control',
        `/api/v1/instruments/iv-sweeps/${sweepId}`,
      ),

    /** POST /api/v1/instruments/{id}/measure — DMM single-shot read.
     *  PR #25 backend; kind=agilent_34461a or sibling DMMs only.
     *  400 on SMU/AFG kinds with a hint pointing at the right endpoint. */
    measure: (instrumentId: string, request: MeasurementRequest) =>
      fetchAPI<MeasurementResponse>(
        'process_control',
        `/api/v1/instruments/${instrumentId}/measure`,
        {
          method: 'POST',
          body: JSON.stringify(request),
        },
      ),

    /** POST /api/v1/instruments/{id}/source — AFG waveform output.
     *  PR #27 backend; kind=tektronix_afg310xx family only. duration_s
     *  null = output stays on after the call; non-null + > 0 auto-stops
     *  after that many seconds (cap 10s for synchronous handlers). */
    source: (instrumentId: string, request: SourceRequest) =>
      fetchAPI<SourceResponse>(
        'process_control',
        `/api/v1/instruments/${instrumentId}/source`,
        {
          method: 'POST',
          body: JSON.stringify(request),
        },
      ),
  },

  // Equipment HTTP API (PR #43) — exposes the equipment / events /
  // alarms tables that the EquipmentManager (PR #36) populates from
  // S6F11 / S5F1 SECS messages.
  equipment: {
    /** GET /api/v1/equipment — all visible equipment for this org. */
    list: () =>
      fetchAPI<EquipmentPayload[]>('process_control', '/api/v1/equipment'),

    /** GET /api/v1/equipment/{id} — one equipment row. */
    get: (id: string) =>
      fetchAPI<EquipmentPayload>('process_control', `/api/v1/equipment/${id}`),

    /** GET /api/v1/equipment/{id}/events — recent CEID firings. */
    events: (id: string, params: { limit?: number; since?: string } = {}) => {
      const q = new URLSearchParams()
      if (params.limit !== undefined) q.set('limit', String(params.limit))
      if (params.since) q.set('since', params.since)
      const qs = q.toString() ? `?${q}` : ''
      return fetchAPI<EquipmentEventPayload[]>(
        'process_control',
        `/api/v1/equipment/${id}/events${qs}`,
      )
    },

    /** GET /api/v1/equipment/{id}/alarms — alarm history with active filter. */
    alarms: (id: string, params: { active?: boolean; limit?: number } = {}) => {
      const q = new URLSearchParams()
      if (params.active !== undefined) q.set('active', String(params.active))
      if (params.limit !== undefined) q.set('limit', String(params.limit))
      const qs = q.toString() ? `?${q}` : ''
      return fetchAPI<EquipmentAlarmPayload[]>(
        'process_control',
        `/api/v1/equipment/${id}/alarms${qs}`,
      )
    },

    /** GET /api/v1/equipment/active-alarms — fab-floor "what's broken now". */
    activeAlarms: (limit?: number) =>
      fetchAPI<EquipmentAlarmPayload[]>(
        'process_control',
        `/api/v1/equipment/active-alarms${limit ? `?limit=${limit}` : ''}`,
      ),
  },
}

// ==================== Helper Functions ====================

// ==================== Auth API (Phase 7 — account lifecycle) ====================
// Bespoke (not fetchAPI): these endpoints return 204 No Content on success,
// and their error bodies carry a `detail` the user must actually see
// ("Current password is incorrect"), not a generic statusText.

export interface AuthMe {
  id: string
  email: string
  name: string
  role: string
  organization_id: string
}

async function authFetch(endpoint: string, options: RequestInit = {}): Promise<Response> {
  const response = await fetch(endpoint, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...authHeader(),
      ...options.headers,
    },
  })
  if (!response.ok) {
    // NOT handleUnauthorized() here: a 403 from change-password is a wrong
    // current password, not a dead session.
    let detail = response.statusText
    try {
      const body = await response.json()
      if (typeof body?.detail === 'string') detail = body.detail
    } catch {
      /* non-JSON body — keep statusText */
    }
    if (response.status === 401) handleUnauthorized()
    throw new APIError(response.status, detail)
  }
  return response
}

export interface AuthSession {
  id: string
  created_at: string
  last_seen_at: string | null
  expires_at: string
  user_agent: string | null
  ip_address: string | null
}

export const authAPI = {
  me: async (): Promise<AuthMe> => {
    const r = await authFetch('/api/v1/lims/auth/me')
    return r.json()
  },
  changePassword: async (currentPassword: string, newPassword: string): Promise<void> => {
    await authFetch('/api/v1/lims/auth/change-password', {
      method: 'POST',
      body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
    })
  },
  sessions: async (): Promise<AuthSession[]> => {
    const r = await authFetch('/api/v1/lims/auth/sessions')
    return r.json()
  },
  revokeSession: async (sessionId: string): Promise<void> => {
    await authFetch(`/api/v1/lims/auth/sessions/${sessionId}`, { method: 'DELETE' })
  },
  changeEmail: async (newEmail: string, currentPassword: string): Promise<void> => {
    await authFetch('/api/v1/lims/auth/change-email', {
      method: 'POST',
      body: JSON.stringify({ new_email: newEmail, current_password: currentPassword }),
    })
  },
}

export function isAPIError(error: unknown): error is APIError {
  return error instanceof APIError
}

export function getErrorMessage(error: unknown): string {
  if (isAPIError(error)) {
    return `API Error (${error.status}): ${error.message}`
  }
  if (error instanceof Error) {
    return error.message
  }
  return 'An unknown error occurred'
}

export { API_BASE_URLS, APIError }
