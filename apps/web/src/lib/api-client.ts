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
  analysis: process.env.NEXT_PUBLIC_ANALYSIS_API_URL || 'http://localhost:8001',
  lims: process.env.NEXT_PUBLIC_LIMS_API_URL || 'http://localhost:8002',
  process_control: isBrowser
    ? ''
    : process.env.NEXT_PUBLIC_PROCESS_CONTROL_API_URL || 'http://localhost:8003',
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

// ==================== LIMS Service API ====================

export const limsAPI = {
  // Health check
  health: () => fetchAPI('lims', '/health'),

  // Sample Management
  samples: {
    create: (data: {
      sample_id?: string
      name: string
      material_type: string
      location: string
      status?: string
    }) => fetchAPI('lims', '/api/lims/samples', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
    list: (params?: { status?: string; material_type?: string; limit?: number }) => {
      const query = new URLSearchParams(params as any).toString()
      return fetchAPI('lims', `/api/lims/samples${query ? `?${query}` : ''}`)
    },
    get: (sampleId: string) => fetchAPI('lims', `/api/lims/samples/${sampleId}`),
    update: (sampleId: string, data: Record<string, any>) =>
      fetchAPI('lims', `/api/lims/samples/${sampleId}`, {
        method: 'PUT',
        body: JSON.stringify(data),
      }),
  },

  // Chain of Custody
  custody: {
    add: (data: {
      sample_id: string
      action: string
      from_user: string
      to_user: string
      from_location: string
      to_location: string
    }) => fetchAPI('lims', '/api/lims/custody', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
    get: (sampleId: string) => fetchAPI('lims', `/api/lims/custody/${sampleId}`),
  },

  // Electronic Lab Notebook
  eln: {
    create: (data: {
      entry_id?: string
      title: string
      content: string
      author: string
      project_id?: string
      linked_samples?: string[]
    }) => fetchAPI('lims', '/api/lims/eln/entries', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
    list: (params?: { author?: string; project_id?: string; limit?: number }) => {
      const query = new URLSearchParams(params as any).toString()
      return fetchAPI('lims', `/api/lims/eln/entries${query ? `?${query}` : ''}`)
    },
    get: (entryId: string) => fetchAPI('lims', `/api/lims/eln/entries/${entryId}`),
  },

  // E-Signatures
  signatures: {
    add: (data: {
      entry_id: string
      user_id: string
      signature_type: string
      reason: string
    }) => fetchAPI('lims', '/api/lims/signatures', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
    get: (entryId: string) => fetchAPI('lims', `/api/lims/signatures/${entryId}`),
  },

  // SOPs
  sops: {
    create: (data: {
      sop_number: string
      title: string
      version: string
      method_name: string
      content: string
      status?: string
    }) => fetchAPI('lims', '/api/lims/sops', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
    list: (params?: { method_name?: string; status?: string }) => {
      const query = new URLSearchParams(params as any).toString()
      return fetchAPI('lims', `/api/lims/sops${query ? `?${query}` : ''}`)
    },
    get: (sopNumber: string) => fetchAPI('lims', `/api/lims/sops/${sopNumber}`),
  },

  // Reports
  reports: {
    generate: (data: {
      run_id: string
      template?: string
      include_plots?: boolean
    }) => fetchAPI('lims', '/api/lims/reports/generate', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // FAIR Export
  export: {
    fair: (data: {
      run_ids: string[]
      include_raw?: boolean
      include_metadata?: boolean
    }) => fetchAPI('lims', '/api/lims/export/fair', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  },

  // Get status
  status: () => fetchAPI('lims', '/api/status'),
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
