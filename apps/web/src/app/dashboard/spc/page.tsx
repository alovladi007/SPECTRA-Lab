'use client'

/**
 * SPC Hub — Statistical Process Control dashboard.
 *
 * Wired to the ANALYSIS unified-SPC backend via `spcApi` (see
 * `@/lib/api/spc`), which proxies to `/api/v1/analysis-spc/*`. Series are
 * created as diffusion/CVD/oxidation runs are charted; when none exist yet the
 * page shows an honest empty state rather than fabricated data.
 *
 * @author Semiconductor Lab Platform Team
 * @version 2.0.0
 */

import React, { useState, useEffect, useCallback } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine,
} from 'recharts';
import {
  AlertTriangle, CheckCircle, Activity, RefreshCw,
  Info, AlertCircle, BarChart3,
} from 'lucide-react';
import spcApi, {
  type UnifiedSPCSeries,
  type UnifiedSPCPoint,
  type SPCViolationSummary,
  type ControlStatus,
} from '@/lib/api/spc';


// ============================================================================
// Helpers
// ============================================================================

const fmt = (n: number | null | undefined, decimals = 3): string => {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(2)}K`;
  return n.toFixed(decimals);
};

const StatusBadge: React.FC<{ status: ControlStatus }> = ({ status }) => {
  switch (status) {
    case 'IN_CONTROL':
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-green-100 text-green-800 rounded-full text-xs font-medium">
          <CheckCircle className="w-3.5 h-3.5" aria-hidden="true" />
          In Control
        </span>
      );
    case 'OUT_OF_CONTROL':
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-red-100 text-red-800 rounded-full text-xs font-medium">
          <AlertTriangle className="w-3.5 h-3.5" aria-hidden="true" />
          Out of Control
        </span>
      );
    case 'WARNING':
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-yellow-100 text-yellow-800 rounded-full text-xs font-medium">
          <AlertCircle className="w-3.5 h-3.5" aria-hidden="true" />
          Warning
        </span>
      );
    default:
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-gray-100 text-gray-800 rounded-full text-xs font-medium">
          <Info className="w-3.5 h-3.5" aria-hidden="true" />
          Unknown
        </span>
      );
  }
};


// ============================================================================
// Control chart for a selected series (real points from getSeriesPoints)
// ============================================================================

interface SeriesChartProps {
  series: UnifiedSPCSeries;
  points: UnifiedSPCPoint[];
  loading: boolean;
  error: string | null;
}

const SeriesChart: React.FC<SeriesChartProps> = ({ series, points, loading, error }) => {
  // Points come back newest-first from the API; show oldest → newest left to right.
  const chartData = [...points]
    .sort((a, b) => new Date(a.ts).getTime() - new Date(b.ts).getTime())
    .map((p, index) => ({
      index: index + 1,
      value: p.value,
      ts: p.ts,
      violates: !!p.violates_rule,
    }));

  return (
    <div className="bg-white rounded-lg shadow p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-lg font-semibold text-gray-900">{series.name}</h3>
          <p className="text-sm text-gray-600">
            {series.parameter} · {series.process_type} · {series.chart_type}
          </p>
        </div>
        <StatusBadge status={series.control_status} />
      </div>

      {loading ? (
        <div className="h-[360px] flex items-center justify-center text-gray-500">
          <RefreshCw className="w-5 h-5 animate-spin mr-2" aria-hidden="true" />
          Loading control chart…
        </div>
      ) : error ? (
        <div className="h-[360px] flex flex-col items-center justify-center text-red-600 gap-2">
          <AlertTriangle className="w-8 h-8" aria-hidden="true" />
          <p className="text-sm font-medium">{error}</p>
        </div>
      ) : chartData.length === 0 ? (
        <div className="h-[360px] flex flex-col items-center justify-center text-gray-500 gap-2">
          <Activity className="w-8 h-8 opacity-50" aria-hidden="true" />
          <p className="text-sm">No data points recorded for this series yet.</p>
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={360}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis
              dataKey="index"
              label={{ value: 'Sample Number', position: 'insideBottom', offset: -5 }}
              stroke="#6b7280"
            />
            <YAxis
              label={{ value: 'Value', angle: -90, position: 'insideLeft' }}
              stroke="#6b7280"
              domain={['auto', 'auto']}
            />
            <Tooltip
              content={({ active, payload }) => {
                if (!active || !payload || !payload.length) return null;
                const d = payload[0].payload as (typeof chartData)[number];
                return (
                  <div className="bg-white p-3 rounded-lg shadow-lg border border-gray-200">
                    <p className="font-semibold text-gray-900">Point {d.index}</p>
                    <p className="text-sm text-gray-600">Value: {fmt(d.value, 4)}</p>
                    <p className="text-xs text-gray-500">{new Date(d.ts).toLocaleString()}</p>
                    {d.violates && (
                      <p className="text-sm text-red-600 font-medium mt-1">Rule violation</p>
                    )}
                  </div>
                );
              }}
            />

            {series.usl !== undefined && series.usl !== null && (
              <ReferenceLine
                y={series.usl}
                stroke="#dc2626"
                strokeWidth={2}
                strokeDasharray="5 5"
                label={{ value: 'USL', position: 'right', fill: '#dc2626' }}
              />
            )}
            {series.lsl !== undefined && series.lsl !== null && (
              <ReferenceLine
                y={series.lsl}
                stroke="#dc2626"
                strokeWidth={2}
                strokeDasharray="5 5"
                label={{ value: 'LSL', position: 'right', fill: '#dc2626' }}
              />
            )}
            {series.ucl !== undefined && series.ucl !== null && (
              <ReferenceLine
                y={series.ucl}
                stroke="#ef4444"
                strokeWidth={2}
                label={{ value: 'UCL', position: 'right', fill: '#ef4444' }}
              />
            )}
            {series.lcl !== undefined && series.lcl !== null && (
              <ReferenceLine
                y={series.lcl}
                stroke="#ef4444"
                strokeWidth={2}
                label={{ value: 'LCL', position: 'right', fill: '#ef4444' }}
              />
            )}
            {series.target !== undefined && series.target !== null && (
              <ReferenceLine
                y={series.target}
                stroke="#3b82f6"
                strokeWidth={2}
                label={{ value: 'Target', position: 'right', fill: '#3b82f6' }}
              />
            )}

            <Line
              type="monotone"
              dataKey="value"
              stroke="#3b82f6"
              strokeWidth={2}
              dot={{ r: 3, fill: '#3b82f6' }}
              activeDot={{ r: 5 }}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      )}

      {/* Limit summary */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 pt-4 border-t border-gray-200">
        <div>
          <p className="text-xs text-gray-500">UCL</p>
          <p className="text-sm font-semibold text-gray-900">{fmt(series.ucl)}</p>
        </div>
        <div>
          <p className="text-xs text-gray-500">Target</p>
          <p className="text-sm font-semibold text-gray-900">{fmt(series.target)}</p>
        </div>
        <div>
          <p className="text-xs text-gray-500">LCL</p>
          <p className="text-sm font-semibold text-gray-900">{fmt(series.lcl)}</p>
        </div>
        <div>
          <p className="text-xs text-gray-500">Cpk</p>
          <p className="text-sm font-semibold text-gray-900">{fmt(series.cpk, 2)}</p>
        </div>
        <div>
          <p className="text-xs text-gray-500">Samples</p>
          <p className="text-sm font-semibold text-gray-900">{series.sample_count}</p>
        </div>
      </div>
    </div>
  );
};


// ============================================================================
// Page
// ============================================================================

const SPCPage: React.FC = () => {
  const [series, setSeries] = useState<UnifiedSPCSeries[]>([]);
  const [violations, setViolations] = useState<SPCViolationSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [points, setPoints] = useState<UnifiedSPCPoint[]>([]);
  const [pointsLoading, setPointsLoading] = useState(false);
  const [pointsError, setPointsError] = useState<string | null>(null);

  const loadSeries = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [seriesData, violationData] = await Promise.all([
        spcApi.getSeries(),
        spcApi.getViolations().catch(() => [] as SPCViolationSummary[]),
      ]);
      setSeries(seriesData);
      setViolations(violationData);
      // Keep the current selection if it still exists, otherwise pick the first.
      setSelectedId((prev) => {
        if (prev && seriesData.some((s) => s.id === prev)) return prev;
        return seriesData.length > 0 ? seriesData[0].id : null;
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load SPC series.');
      setSeries([]);
      setViolations([]);
      setSelectedId(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSeries();
  }, [loadSeries]);

  // Load points for the selected series.
  useEffect(() => {
    if (!selectedId) {
      setPoints([]);
      setPointsError(null);
      return;
    }
    let cancelled = false;
    setPointsLoading(true);
    setPointsError(null);
    spcApi
      .getSeriesPoints(selectedId, { limit: 200 })
      .then((pts) => {
        if (!cancelled) setPoints(pts);
      })
      .catch((e) => {
        if (!cancelled) {
          setPointsError(e instanceof Error ? e.message : 'Failed to load points.');
          setPoints([]);
        }
      })
      .finally(() => {
        if (!cancelled) setPointsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const selectedSeries = series.find((s) => s.id === selectedId) ?? null;

  const summary = {
    total: series.length,
    inControl: series.filter((s) => s.control_status === 'IN_CONTROL').length,
    warning: series.filter((s) => s.control_status === 'WARNING').length,
    outOfControl: series.filter((s) => s.control_status === 'OUT_OF_CONTROL').length,
    violations: series.reduce((sum, s) => sum + (s.violation_count || 0), 0),
  };

  // -- Loading --------------------------------------------------------------
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 p-6 flex items-center justify-center">
        <div className="text-center">
          <Activity className="w-12 h-12 text-blue-600 animate-spin mx-auto mb-4" aria-hidden="true" />
          <p className="text-gray-600 font-medium">Loading SPC series…</p>
          <p className="text-sm text-gray-500 mt-2">Fetching from the analysis SPC service</p>
        </div>
      </div>
    );
  }

  // -- Error ----------------------------------------------------------------
  if (error) {
    return (
      <div className="min-h-screen bg-gray-50 p-6">
        <div className="max-w-7xl mx-auto">
          <Header onRefresh={loadSeries} summary={summary} />
          <div className="bg-white rounded-lg shadow p-12 flex flex-col items-center justify-center text-center mt-6">
            <AlertTriangle className="w-12 h-12 text-red-500 mb-4" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-gray-900">Could not load SPC data</h2>
            <p className="text-sm text-red-600 mt-2 max-w-md">{error}</p>
            <button
              onClick={loadSeries}
              className="mt-4 inline-flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
            >
              <RefreshCw className="w-4 h-4" aria-hidden="true" />
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  // -- Main -----------------------------------------------------------------
  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        <Header onRefresh={loadSeries} summary={summary} />

        {series.length === 0 ? (
          // -- Honest empty state --
          <div className="bg-white rounded-lg shadow p-12 flex flex-col items-center justify-center text-center">
            <BarChart3 className="w-12 h-12 text-gray-300 mb-4" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-gray-900">No SPC series yet</h2>
            <p className="text-sm text-gray-500 mt-2 max-w-md">
              Series are created as diffusion/CVD/oxidation runs are charted. Once a
              run records control data it will appear here automatically.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Series table */}
            <div className="lg:col-span-1">
              <div className="bg-white rounded-lg shadow overflow-hidden">
                <div className="px-4 py-3 border-b border-gray-200">
                  <h3 className="text-sm font-semibold text-gray-900">
                    SPC Series ({series.length})
                  </h3>
                </div>
                <div className="divide-y divide-gray-100 max-h-[640px] overflow-y-auto">
                  {series.map((s) => {
                    const active = s.id === selectedId;
                    return (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => setSelectedId(s.id)}
                        className={`w-full text-left px-4 py-3 transition-colors focus:outline-none focus:ring-2 focus:ring-inset focus:ring-blue-500 ${
                          active ? 'bg-blue-50' : 'hover:bg-gray-50'
                        }`}
                        aria-pressed={active}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <p className="text-sm font-medium text-gray-900 truncate">{s.name}</p>
                            <p className="text-xs text-gray-500 truncate">
                              {s.parameter} · {s.process_type}
                            </p>
                          </div>
                          <StatusBadge status={s.control_status} />
                        </div>
                        <div className="mt-2 flex items-center gap-4 text-xs text-gray-600">
                          <span>Cpk {fmt(s.cpk, 2)}</span>
                          <span>{s.sample_count} samples</span>
                          {s.violation_count > 0 && (
                            <span className="text-red-600 font-medium">
                              {s.violation_count} violations
                            </span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Recent violations from getViolations */}
              {violations.length > 0 && (
                <div className="bg-white rounded-lg shadow overflow-hidden mt-6">
                  <div className="px-4 py-3 border-b border-gray-200">
                    <h3 className="text-sm font-semibold text-gray-900 flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 text-red-500" aria-hidden="true" />
                      Recent Violations
                    </h3>
                  </div>
                  <ul className="divide-y divide-gray-100 max-h-72 overflow-y-auto">
                    {violations.map((v) => (
                      <li key={`${v.series_id}-${v.parameter}`} className="px-4 py-3">
                        <div className="flex items-center justify-between gap-2">
                          <p className="text-sm font-medium text-gray-900 truncate">
                            {v.series_name}
                          </p>
                          <span className="text-xs font-medium text-red-600">
                            {v.violation_count}
                          </span>
                        </div>
                        <p className="text-xs text-gray-500">
                          {v.parameter} · {v.process_type}
                          {v.latest_violation_time
                            ? ` · ${new Date(v.latest_violation_time).toLocaleString()}`
                            : ''}
                        </p>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {/* Selected series chart */}
            <div className="lg:col-span-2">
              {selectedSeries ? (
                <SeriesChart
                  series={selectedSeries}
                  points={points}
                  loading={pointsLoading}
                  error={pointsError}
                />
              ) : (
                <div className="bg-white rounded-lg shadow p-12 text-center text-gray-500">
                  Select a series to view its control chart.
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};


// ============================================================================
// Header
// ============================================================================

interface HeaderProps {
  onRefresh: () => void;
  summary: {
    total: number;
    inControl: number;
    warning: number;
    outOfControl: number;
    violations: number;
  };
}

const Header: React.FC<HeaderProps> = ({ onRefresh, summary }) => (
  <div className="bg-white rounded-lg shadow p-6">
    <div className="flex items-center justify-between mb-4">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Statistical Process Control</h1>
        <p className="text-sm text-gray-600 mt-1">
          Process monitoring across diffusion, CVD and oxidation
        </p>
      </div>
      <button
        onClick={onRefresh}
        className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
      >
        <RefreshCw className="w-4 h-4" aria-hidden="true" />
        Refresh
      </button>
    </div>

    <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
      <div className="p-3 bg-gray-50 rounded-lg">
        <p className="text-xs text-gray-500">Series</p>
        <p className="text-lg font-bold text-gray-900">{summary.total}</p>
      </div>
      <div className="p-3 bg-green-50 rounded-lg">
        <p className="text-xs text-green-600">In Control</p>
        <p className="text-lg font-bold text-green-900">{summary.inControl}</p>
      </div>
      <div className="p-3 bg-yellow-50 rounded-lg">
        <p className="text-xs text-yellow-600">Warning</p>
        <p className="text-lg font-bold text-yellow-900">{summary.warning}</p>
      </div>
      <div className="p-3 bg-red-50 rounded-lg">
        <p className="text-xs text-red-600">Out of Control</p>
        <p className="text-lg font-bold text-red-900">{summary.outOfControl}</p>
      </div>
      <div className="p-3 bg-gray-50 rounded-lg">
        <p className="text-xs text-gray-500">Violations</p>
        <p className="text-lg font-bold text-red-600">{summary.violations}</p>
      </div>
    </div>
  </div>
);


export default SPCPage;
