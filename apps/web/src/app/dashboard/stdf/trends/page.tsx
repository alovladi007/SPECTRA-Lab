'use client';

import { authHeader } from '@/lib/api-client';
/**
 * STDF Trends
 * -----------
 * Two operations-facing charts that consume the trend endpoints
 * from PR #32:
 *
 *   GET /api/v1/stdf/trends/yield        — line chart of yield% across
 *                                          recent uploads, chronologically
 *   GET /api/v1/stdf/trends/parametric/{test_num}
 *                                        — Cpk drift for one parametric
 *                                          test across recent uploads
 *
 * Both endpoints support part_typ / lot_id / since / until / limit query
 * filters; this page exposes part_typ + limit + a 30-day default window.
 */

import { useEffect, useState, useCallback } from 'react';
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts';
import { AlertTriangle, TrendingDown, TrendingUp } from 'lucide-react';

// ---------------------------------------------------------------------------
// Response types — mirror PR #32 schemas
// ---------------------------------------------------------------------------

interface YieldTrendPoint {
  import_id: string;
  filename: string;
  lot_id: string | null;
  part_typ: string | null;
  created_at: string;
  total_dut: number;
  passed: number;
  failed: number;
  yield_pct: number;
}

interface YieldTrendResponse {
  series: YieldTrendPoint[];
  count: number;
}

interface ParametricTrendPoint {
  import_id: string;
  lot_id: string | null;
  part_typ: string | null;
  created_at: string;
  count: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  lo_limit: number | null;
  hi_limit: number | null;
  cpk: number | null;
  out_of_limits: number;
}

interface ParametricTrendResponse {
  test_num: number;
  test_txt: string;
  units: string;
  series: ParametricTrendPoint[];
  count: number;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const formatPoint = (iso: string): string => {
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  return d.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
};

// 30-day rolling window — matches what fab reliability engineers
// typically look at on a Monday morning.
const defaultSince = (): string => {
  const d = new Date();
  d.setDate(d.getDate() - 30);
  return d.toISOString();
};

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function STDFTrendsPage() {
  // Filter controls.
  const [partTyp, setPartTyp] = useState('');
  const [appliedPartTyp, setAppliedPartTyp] = useState('');
  const [testNum, setTestNum] = useState('');
  const [appliedTestNum, setAppliedTestNum] = useState<number | null>(null);

  // Data.
  const [yieldTrend, setYieldTrend] = useState<YieldTrendResponse | null>(null);
  const [parametricTrend, setParametricTrend] = useState<ParametricTrendResponse | null>(null);
  const [yieldError, setYieldError] = useState<string | null>(null);
  const [parametricError, setParametricError] = useState<string | null>(null);
  const [yieldLoading, setYieldLoading] = useState(true);
  const [parametricLoading, setParametricLoading] = useState(false);

  // --- yield trend ---------------------------------------------------------

  const fetchYield = useCallback(async () => {
    setYieldLoading(true);
    setYieldError(null);
    try {
      const params = new URLSearchParams({
        since: defaultSince(),
        limit: '100',
      });
      if (appliedPartTyp) params.set('part_typ', appliedPartTyp);
      const res = await fetch(`/api/v1/stdf/trends/yield?${params.toString()}`, {
        headers: authHeader(),
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(detail?.detail || `HTTP ${res.status}`);
      }
      setYieldTrend((await res.json()) as YieldTrendResponse);
    } catch (e) {
      setYieldError((e as Error).message);
    } finally {
      setYieldLoading(false);
    }
  }, [appliedPartTyp]);

  useEffect(() => {
    fetchYield();
  }, [fetchYield]);

  // --- parametric trend ----------------------------------------------------

  const fetchParametric = useCallback(async () => {
    if (appliedTestNum === null) {
      setParametricTrend(null);
      return;
    }
    setParametricLoading(true);
    setParametricError(null);
    try {
      const params = new URLSearchParams({
        since: defaultSince(),
        limit: '100',
      });
      if (appliedPartTyp) params.set('part_typ', appliedPartTyp);
      const res = await fetch(
        `/api/v1/stdf/trends/parametric/${appliedTestNum}?${params.toString()}`,
        { headers: authHeader() }
      );
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(detail?.detail || `HTTP ${res.status}`);
      }
      setParametricTrend((await res.json()) as ParametricTrendResponse);
    } catch (e) {
      setParametricError((e as Error).message);
    } finally {
      setParametricLoading(false);
    }
  }, [appliedTestNum, appliedPartTyp]);

  useEffect(() => {
    fetchParametric();
  }, [fetchParametric]);

  // --- handlers ------------------------------------------------------------

  const applyFilters = () => {
    setAppliedPartTyp(partTyp);
    const n = parseInt(testNum, 10);
    setAppliedTestNum(Number.isFinite(n) ? n : null);
  };

  // --- derived -------------------------------------------------------------

  const yieldChartData =
    yieldTrend?.series.map((p) => ({
      t: formatPoint(p.created_at),
      yield_pct: p.yield_pct,
      lot_id: p.lot_id || '—',
      part_typ: p.part_typ || '—',
      total_dut: p.total_dut,
      passed: p.passed,
      failed: p.failed,
    })) ?? [];

  // Mean yield + std for the band marker.
  const yieldMean =
    yieldChartData.length > 0
      ? yieldChartData.reduce((s, p) => s + p.yield_pct, 0) / yieldChartData.length
      : null;

  // Trend direction — compare first half vs second half mean for a hint.
  const yieldDirection = (() => {
    if (yieldChartData.length < 4) return null;
    const half = Math.floor(yieldChartData.length / 2);
    const early = yieldChartData.slice(0, half);
    const late = yieldChartData.slice(half);
    const meanE = early.reduce((s, p) => s + p.yield_pct, 0) / early.length;
    const meanL = late.reduce((s, p) => s + p.yield_pct, 0) / late.length;
    return meanL - meanE;
  })();

  const parametricChartData =
    parametricTrend?.series.map((p) => ({
      t: formatPoint(p.created_at),
      mean: p.mean,
      cpk: p.cpk,
      lo_limit: p.lo_limit,
      hi_limit: p.hi_limit,
      lot_id: p.lot_id || '—',
    })) ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">STDF Trends</h1>
        <p className="text-gray-400 text-sm mt-1">
          Yield + parametric Cpk drift across recent uploads. Default
          window: 30 days. Filter by part type and pick a specific test
          number for Cpk drift.
        </p>
      </div>

      {/* Filters */}
      <Card>
        <CardContent className="pt-6">
          <div className="grid gap-3 sm:grid-cols-3 items-end">
            <div className="space-y-1">
              <Label htmlFor="part_typ">Part type (optional)</Label>
              <Input
                id="part_typ"
                placeholder="e.g. MOSFET-A"
                value={partTyp}
                onChange={(e) => setPartTyp(e.target.value)}
              />
            </div>
            <div className="space-y-1">
              <Label htmlFor="test_num">Test number (for Cpk drift)</Label>
              <Input
                id="test_num"
                type="number"
                placeholder="e.g. 100"
                value={testNum}
                onChange={(e) => setTestNum(e.target.value)}
              />
            </div>
            <Button onClick={applyFilters}>Apply filters</Button>
          </div>
        </CardContent>
      </Card>

      {/* Yield trend */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-3">
            Yield trend
            {yieldDirection !== null && (
              <Badge
                variant={yieldDirection >= 0 ? 'default' : 'destructive'}
                className="font-mono"
              >
                {yieldDirection >= 0 ? (
                  <TrendingUp className="w-3 h-3 mr-1" />
                ) : (
                  <TrendingDown className="w-3 h-3 mr-1" />
                )}
                {yieldDirection >= 0 ? '+' : ''}
                {yieldDirection.toFixed(1)}%
              </Badge>
            )}
          </CardTitle>
          <CardDescription>
            {yieldTrend
              ? `${yieldTrend.count} upload${yieldTrend.count === 1 ? '' : 's'} in window` +
                (yieldMean ? ` • mean ${yieldMean.toFixed(1)}%` : '')
              : 'Loading…'}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {yieldError && (
            <Alert variant="destructive" className="mb-4">
              <AlertTriangle className="w-4 h-4" />
              <AlertDescription>{yieldError}</AlertDescription>
            </Alert>
          )}
          {!yieldLoading && yieldChartData.length === 0 && !yieldError && (
            <p className="text-gray-400 text-sm py-8 text-center">
              No uploads in the 30-day window
              {appliedPartTyp ? ` matching part_typ=${appliedPartTyp}` : ''}.
            </p>
          )}
          {yieldChartData.length > 0 && (
            <div style={{ width: '100%', height: 320 }}>
              <ResponsiveContainer>
                <LineChart data={yieldChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                  <XAxis dataKey="t" stroke="#9ca3af" />
                  <YAxis
                    stroke="#9ca3af"
                    domain={[0, 100]}
                    label={{ value: '%', angle: -90, position: 'insideLeft', fill: '#9ca3af' }}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151' }}
                    formatter={(value: number) => [`${value.toFixed(2)}%`, 'yield']}
                  />
                  <Legend />
                  {yieldMean !== null && (
                    <ReferenceLine
                      y={yieldMean}
                      stroke="#6b7280"
                      strokeDasharray="3 3"
                      label={{ value: `mean ${yieldMean.toFixed(1)}%`, fill: '#9ca3af', position: 'right' }}
                    />
                  )}
                  <Line
                    type="monotone"
                    dataKey="yield_pct"
                    name="yield"
                    stroke="#3b82f6"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Parametric Cpk drift */}
      {appliedTestNum !== null && (
        <Card>
          <CardHeader>
            <CardTitle>
              Cpk drift — test #{appliedTestNum}
              {parametricTrend?.test_txt && (
                <span className="text-gray-400 font-normal ml-2">
                  ({parametricTrend.test_txt}
                  {parametricTrend.units ? ` ${parametricTrend.units}` : ''})
                </span>
              )}
            </CardTitle>
            <CardDescription>
              {parametricTrend
                ? `${parametricTrend.count} measurement${parametricTrend.count === 1 ? '' : 's'} in window`
                : parametricLoading
                  ? 'Loading…'
                  : ''}
            </CardDescription>
          </CardHeader>
          <CardContent>
            {parametricError && (
              <Alert variant="destructive" className="mb-4">
                <AlertTriangle className="w-4 h-4" />
                <AlertDescription>{parametricError}</AlertDescription>
              </Alert>
            )}
            {!parametricLoading && parametricChartData.length === 0 && !parametricError && (
              <p className="text-gray-400 text-sm py-8 text-center">
                No data for test #{appliedTestNum} in the 30-day window.
              </p>
            )}
            {parametricChartData.length > 0 && (
              <div className="space-y-6">
                {/* Cpk chart */}
                <div style={{ width: '100%', height: 280 }}>
                  <ResponsiveContainer>
                    <LineChart data={parametricChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                      <XAxis dataKey="t" stroke="#9ca3af" />
                      <YAxis stroke="#9ca3af" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151' }}
                      />
                      <Legend />
                      {/* Cpk capability tier markers */}
                      <ReferenceLine
                        y={1.33}
                        stroke="#10b981"
                        strokeDasharray="3 3"
                        label={{ value: 'capable (1.33)', fill: '#10b981', position: 'right', fontSize: 11 }}
                      />
                      <ReferenceLine
                        y={1.0}
                        stroke="#eab308"
                        strokeDasharray="3 3"
                        label={{ value: 'marginal (1.0)', fill: '#eab308', position: 'right', fontSize: 11 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="cpk"
                        name="Cpk"
                        stroke="#8b5cf6"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                {/* Mean drift chart with limit bands */}
                <div style={{ width: '100%', height: 280 }}>
                  <p className="text-sm text-gray-400 mb-2">
                    Mean value with spec limits
                  </p>
                  <ResponsiveContainer>
                    <LineChart data={parametricChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                      <XAxis dataKey="t" stroke="#9ca3af" />
                      <YAxis stroke="#9ca3af" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151' }}
                      />
                      <Legend />
                      {parametricChartData[0]?.lo_limit !== null &&
                        parametricChartData[0]?.lo_limit !== undefined && (
                          <ReferenceLine
                            y={parametricChartData[0].lo_limit as number}
                            stroke="#ef4444"
                            strokeDasharray="3 3"
                            label={{ value: 'LSL', fill: '#ef4444', position: 'right' }}
                          />
                        )}
                      {parametricChartData[0]?.hi_limit !== null &&
                        parametricChartData[0]?.hi_limit !== undefined && (
                          <ReferenceLine
                            y={parametricChartData[0].hi_limit as number}
                            stroke="#ef4444"
                            strokeDasharray="3 3"
                            label={{ value: 'USL', fill: '#ef4444', position: 'right' }}
                          />
                        )}
                      <Line
                        type="monotone"
                        dataKey="mean"
                        name="mean"
                        stroke="#3b82f6"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {appliedTestNum === null && (
        <Alert>
          <AlertDescription>
            Tip: enter a test number above and Apply filters to see the
            Cpk drift chart for that specific parametric test.
          </AlertDescription>
        </Alert>
      )}
    </div>
  );
}
