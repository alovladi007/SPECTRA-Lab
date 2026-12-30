/**
 * The analysis and process-control services own different SPC records.
 * Both resolve the organization from the signed-in user's access token.
 */
import { getAccessToken } from '@/lib/api-client'
import { useAuthStore } from '@/stores/useAuthStore'

export type ProcessType = 'diffusion' | 'cvd' | 'oxidation' | 'ion' | 'rtp'
export type ControlStatus = 'IN_CONTROL' | 'OUT_OF_CONTROL' | 'WARNING' | 'NO_DATA'

export interface UnifiedSPCSeries {
  id: string
  org_id: string
  name: string
  parameter: string
  process_type: ProcessType
  chart_type: string | null
  control_status: ControlStatus
  ucl: number | null
  lcl: number | null
  target: number | null
  usl: number | null
  lsl: number | null
  mean: number | null
  std_dev: number | null
  cp: number | null
  cpk: number | null
  sample_count: number
  violation_count: number
  created_at: string
  updated_at: string | null
}

export interface UnifiedSPCPoint {
  id: string
  series_id: string
  value: number
  ts: string
  process_type: ProcessType
  violates_rule: boolean | null
  rule_violations: string[] | null
  run_id: string | null
}

export interface SPCViolationSummary {
  series_id: string
  series_name: string
  parameter: string
  process_type: ProcessType
  violation_count: number
  latest_violation_time: string | null
  control_status: ControlStatus
}

export interface SPCDashboardResponse {
  total_series: number
  by_process: Record<ProcessType, number>
  in_control_count: number
  out_of_control_count: number
  warning_count: number
  no_data_count: number
  total_violations: number
  recent_violations: SPCViolationSummary[]
  top_violating_parameters: {
    parameter: string
    total_violations: number
    series_count: number
  }[]
  capability_summary: {
    series_count: number
    average_cpk: number | null
    min_cpk: number | null
    max_cpk: number | null
    capable_count: number
    marginal_count: number
    incapable_count: number
  }
}

export interface SPCParameterInfo {
  parameter: string
  processes: ProcessType[]
  total_series: number
}

type Page = { skip?: number; limit?: number }
type DateRange = { start_date?: string; end_date?: string }
type Query = Record<string, string | number | boolean | undefined>

const sessionChanged = 'Your session changed. Refresh SPC to load the current account.'

function spcSession() {
  const auth = useAuthStore.getState()
  const token = auth.tokens?.access_token
  if (!auth.isAuthenticated || auth.loading || !auth.user || !token) {
    throw new Error('Sign in to view SPC data.')
  }
  // A storage event may still be queued. Never send the next account's
  // bearer token for a request originating from the previous account's UI.
  if (getAccessToken() !== token) {
    auth._hydrate()
    throw new Error(sessionChanged)
  }
  const { organization_id, id, role } = auth.user
  return { token, scope: [organization_id, id, role].join('/') }
}

async function request<T>(
  path: string,
  params: Query,
  signal?: AbortSignal,
  method: 'GET' | 'POST' = 'GET',
): Promise<T> {
  const { token, scope } = spcSession()
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) query.set(key, String(value))
  }
  const response = await fetch(path + (query.size ? '?' + query : ''), {
    method,
    cache: 'no-store',
    headers: { Authorization: 'Bearer ' + token },
    signal,
  })
  if (!response.ok) {
    if (response.status === 401) throw new Error('Your session expired. Sign in again.')
    if (response.status === 403) throw new Error('Your account does not have permission for this action.')
    throw new Error('SPC request failed (HTTP ' + response.status + ').')
  }
  const data = await response.json()
  // Silent token renewal may keep the same account. A change of user,
  // organization or role invalidates responses already in flight.
  if (spcSession().scope !== scope) throw new Error(sessionChanged)
  return data
}

const analysis = '/api/v1/analysis-spc'
export const spcApi = {
  getSeries(params: Page & {
    process_type?: ProcessType
    status?: ControlStatus
    parameter?: string
  } = {}, signal?: AbortSignal) {
    return request<UnifiedSPCSeries[]>(analysis + '/series', params, signal)
  },

  getSeriesPoints(seriesId: string, params: Page & DateRange = {}, signal?: AbortSignal) {
    return request<UnifiedSPCPoint[]>(
      analysis + '/series/' + encodeURIComponent(seriesId) + '/points', params, signal,
    )
  },

  getViolations(params: Page & DateRange & {
    process_type?: ProcessType
    min_violations?: number
  } = {}, signal?: AbortSignal) {
    return request<SPCViolationSummary[]>(analysis + '/violations', params, signal)
  },

  getDashboard(signal?: AbortSignal) {
    return request<SPCDashboardResponse>(analysis + '/dashboard', {}, signal)
  },

  getParameters(params: { process_type?: ProcessType } = {}, signal?: AbortSignal) {
    return request<SPCParameterInfo[]>(analysis + '/parameters', params, signal)
  },
}

export interface ProcessSPCSeries {
  id: string
  organization_id: string
  name: string
  metric: string
  chart_type: string | null
  path: string
  subgroup_size: number | null
  ctrl_lcl: number | null
  ctrl_ucl: number | null
  spec_lcl: number | null
  spec_ucl: number | null
}

export interface ProcessSPCPoint {
  id: string
  series_id: string
  ts: string
  value: number | null
  moving_range: number | null
  subgroup: string | null
  violations: { rules?: string[] }
}

export interface ProcessSPCAlert {
  id: string
  series_id: string
  point_id: string
  rule: string
  severity: string
  summary: string
  acknowledged: boolean
  opened_at: string
  acknowledged_at: string | null
}

const control = '/api/v1/spc'
export const processSpcApi = {
  getSeries(params: Page, signal: AbortSignal) {
    return request<ProcessSPCSeries[]>(control + '/series', params, signal)
  },
  getPoints(seriesId: string, params: Page, signal: AbortSignal) {
    return request<ProcessSPCPoint[]>(
      control + '/series/' + encodeURIComponent(seriesId) + '/points', params, signal,
    )
  },
  getAlerts(params: Page, signal: AbortSignal) {
    return request<ProcessSPCAlert[]>(
      control + '/alerts', { ...params, acknowledged: false }, signal,
    )
  },
  acknowledge(alertId: string) {
    return request<ProcessSPCAlert>(
      control + '/alerts/' + encodeURIComponent(alertId) + '/acknowledge', {}, undefined, 'POST',
    )
  },
}

export default spcApi
