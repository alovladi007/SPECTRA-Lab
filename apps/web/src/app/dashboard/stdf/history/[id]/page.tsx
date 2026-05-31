'use client';

import { authHeader } from '@/lib/api-client';
/**
 * STDF Import Detail
 * ------------------
 * Re-fetches a single stdf_imports row (with all parametric summaries,
 * wafer map, and warnings) by uuid. Backed by GET /api/v1/stdf/imports/{id}
 * from PR #31. Tenant isolation is enforced by Postgres RLS — a row
 * from another org returns 404 (looks like "doesn't exist") rather
 * than 403, so the page doesn't leak tenancy info.
 */

import { useEffect, useState, useCallback } from 'react';
import Link from 'next/link';
import { useParams } from 'next/navigation';
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Alert, AlertDescription } from '@/components/ui/alert';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import {
  ArrowLeft,
  AlertTriangle,
  CheckCircle2,
  FileText,
} from 'lucide-react';

// ---------------------------------------------------------------------------
// Response types — same shape as the upload endpoint's response (the GET
// detail handler returns stdf_import_to_full_payload).
// ---------------------------------------------------------------------------

interface YieldSummary {
  total_dut: number;
  passed: number;
  failed: number;
  yield_pct: number;
  bin_counts: Record<string, number>;
  lot_id: string | null;
  part_typ: string | null;
  tstr_typ: string | null;
  x_range: [number, number] | null;
  y_range: [number, number] | null;
}

interface ParametricSummary {
  test_num: number;
  test_txt: string;
  units: string;
  count: number;
  invalid: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  p1: number;
  p50: number;
  p99: number;
  lo_limit: number | null;
  hi_limit: number | null;
  cpk: number | null;
  out_of_limits: number;
}

interface WaferMapEntry {
  x: number;
  y: number;
  hard_bin: number;
  passed: boolean;
  part_id: string;
}

interface WaferMap {
  extent: [number, number, number, number];
  entry_count: number;
  entries: WaferMapEntry[];
}

interface STDFFullDetail {
  id: string;
  filename: string;
  size_bytes: number;
  parse_duration_ms: number;
  yield_summary: YieldSummary;
  parametric_summaries: ParametricSummary[];
  wafer_map: WaferMap | null;
  unknown_record_count: number;
  warnings: string[];
  created_at: string | null;
}

// ---------------------------------------------------------------------------
// Helpers — duplicated from the upload page. Kept inline to avoid an
// internal-only shared module that'd need its own tests; the
// duplicated logic is tiny.
// ---------------------------------------------------------------------------

const formatNumber = (n: number, digits = 3): string => {
  if (!isFinite(n)) return '—';
  if (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e6) return n.toExponential(digits);
  return n.toFixed(digits);
};

const formatBytes = (b: number): string => {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(2)} MB`;
};

const cpkColor = (cpk: number | null): string => {
  if (cpk === null) return 'text-gray-400';
  if (cpk >= 1.67) return 'text-emerald-500';
  if (cpk >= 1.33) return 'text-green-500';
  if (cpk >= 1.0) return 'text-yellow-500';
  return 'text-red-500';
};

function WaferMapView({ wm }: { wm: WaferMap }) {
  const [xMin, xMax, yMin, yMax] = wm.extent;
  const w = xMax - xMin + 1;
  const h = yMax - yMin + 1;
  const cellPx = Math.min(24, Math.floor(400 / Math.max(w, h)));
  const svgW = w * cellPx;
  const svgH = h * cellPx;
  return (
    <div className="flex flex-col items-center">
      <svg width={svgW} height={svgH} className="border border-gray-700" viewBox={`0 0 ${svgW} ${svgH}`}>
        {wm.entries.map((e) => (
          <rect
            key={`${e.x},${e.y}`}
            x={(e.x - xMin) * cellPx}
            y={(e.y - yMin) * cellPx}
            width={cellPx}
            height={cellPx}
            fill={e.passed ? '#10b981' : '#ef4444'}
            stroke="#1f2937"
            strokeWidth="0.5"
          >
            <title>{`(${e.x}, ${e.y}) ${e.part_id || 'unnamed'} — bin ${e.hard_bin} — ${e.passed ? 'PASS' : 'FAIL'}`}</title>
          </rect>
        ))}
      </svg>
      <div className="mt-2 text-xs text-gray-400 flex gap-4">
        <span className="flex items-center gap-1"><span className="inline-block w-3 h-3 bg-emerald-500" /> pass</span>
        <span className="flex items-center gap-1"><span className="inline-block w-3 h-3 bg-red-500" /> fail</span>
        <span>extent: ({xMin},{yMin}) → ({xMax},{yMax})</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function STDFImportDetailPage() {
  const params = useParams<{ id: string }>();
  const importId = params?.id;
  const [data, setData] = useState<STDFFullDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const fetchDetail = useCallback(async () => {
    if (!importId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`/api/v1/stdf/imports/${importId}`, {
        headers: authHeader(),
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(detail?.detail || `Fetch failed: HTTP ${res.status}`);
      }
      setData((await res.json()) as STDFFullDetail);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, [importId]);

  useEffect(() => {
    fetchDetail();
  }, [fetchDetail]);

  const binChartData =
    data
      ? Object.entries(data.yield_summary.bin_counts)
          .map(([bin, n]) => ({ bin: `Bin ${bin}`, count: n }))
          .sort(
            (a, b) =>
              parseInt(a.bin.split(' ')[1]) - parseInt(b.bin.split(' ')[1])
          )
      : [];

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <Link
          href="/dashboard/stdf/history"
          className="text-blue-400 hover:text-blue-300 inline-flex items-center gap-1 text-sm"
        >
          <ArrowLeft className="w-4 h-4" /> back to history
        </Link>
      </div>

      {loading && <p className="text-gray-400">Loading…</p>}

      {error && (
        <Alert variant="destructive">
          <AlertTriangle className="w-4 h-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {data && (
        <>
          <div>
            <h1 className="text-2xl font-bold tracking-tight">{data.filename}</h1>
            <p className="text-gray-400 text-sm mt-1">
              {formatBytes(data.size_bytes)} • parsed in{' '}
              {data.parse_duration_ms.toFixed(0)} ms
              {data.created_at && ` • imported ${new Date(data.created_at).toLocaleString()}`}
            </p>
          </div>

          <div className="grid gap-6 md:grid-cols-3">
            <Card>
              <CardHeader>
                <CardTitle className="text-sm font-medium text-gray-400">Yield</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold">
                  {data.yield_summary.yield_pct.toFixed(2)}%
                </div>
                <p className="text-xs text-gray-400 mt-1">
                  {data.yield_summary.passed} passed / {data.yield_summary.total_dut} total
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm font-medium text-gray-400">Lot</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-xl font-semibold truncate">
                  {data.yield_summary.lot_id || '—'}
                </div>
                <p className="text-xs text-gray-400 mt-1">
                  {data.yield_summary.part_typ || '—'} • {data.yield_summary.tstr_typ || '—'}
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm font-medium text-gray-400">Import</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-sm flex items-center gap-2">
                  <FileText className="w-4 h-4" />
                  <Badge variant="outline" className="font-mono text-xs">
                    {data.id.slice(0, 8)}…
                  </Badge>
                </div>
                <p className="text-xs text-gray-400 mt-1">
                  {data.parametric_summaries.length} parametric tests
                </p>
              </CardContent>
            </Card>
          </div>

          {binChartData.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>Bin distribution</CardTitle>
                <CardDescription>
                  hard-bin counts across all {data.yield_summary.total_dut} parts
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div style={{ width: '100%', height: 260 }}>
                  <ResponsiveContainer>
                    <BarChart data={binChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                      <XAxis dataKey="bin" stroke="#9ca3af" />
                      <YAxis stroke="#9ca3af" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151' }}
                      />
                      <Bar dataKey="count" fill="#3b82f6" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          )}

          {data.wafer_map && (
            <Card>
              <CardHeader>
                <CardTitle>Wafer map</CardTitle>
                <CardDescription>
                  {data.wafer_map.entry_count} dies, pass/fail by hard-bin
                </CardDescription>
              </CardHeader>
              <CardContent>
                <WaferMapView wm={data.wafer_map} />
              </CardContent>
            </Card>
          )}

          {data.parametric_summaries.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>Parametric summary</CardTitle>
                <CardDescription>
                  Cpk tiered: green ≥ 1.33 (capable), yellow ≥ 1.0
                  (marginal), red &lt; 1.0 (incapable)
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="overflow-x-auto">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Test #</TableHead>
                        <TableHead>Name</TableHead>
                        <TableHead>Units</TableHead>
                        <TableHead className="text-right">N</TableHead>
                        <TableHead className="text-right">Mean</TableHead>
                        <TableHead className="text-right">Std</TableHead>
                        <TableHead className="text-right">Min</TableHead>
                        <TableHead className="text-right">Max</TableHead>
                        <TableHead className="text-right">LSL</TableHead>
                        <TableHead className="text-right">USL</TableHead>
                        <TableHead className="text-right">Cpk</TableHead>
                        <TableHead className="text-right">OOL</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {data.parametric_summaries.map((p) => (
                        <TableRow key={p.test_num}>
                          <TableCell className="font-mono">{p.test_num}</TableCell>
                          <TableCell>{p.test_txt || '—'}</TableCell>
                          <TableCell className="text-gray-400">{p.units || '—'}</TableCell>
                          <TableCell className="text-right">{p.count}</TableCell>
                          <TableCell className="text-right font-mono">{formatNumber(p.mean)}</TableCell>
                          <TableCell className="text-right font-mono">{formatNumber(p.std)}</TableCell>
                          <TableCell className="text-right font-mono">{formatNumber(p.min)}</TableCell>
                          <TableCell className="text-right font-mono">{formatNumber(p.max)}</TableCell>
                          <TableCell className="text-right font-mono text-gray-400">
                            {p.lo_limit !== null ? formatNumber(p.lo_limit) : '—'}
                          </TableCell>
                          <TableCell className="text-right font-mono text-gray-400">
                            {p.hi_limit !== null ? formatNumber(p.hi_limit) : '—'}
                          </TableCell>
                          <TableCell className={`text-right font-mono font-semibold ${cpkColor(p.cpk)}`}>
                            {p.cpk !== null ? p.cpk.toFixed(2) : '—'}
                          </TableCell>
                          <TableCell className="text-right">
                            {p.out_of_limits > 0 ? (
                              <Badge variant="destructive">{p.out_of_limits}</Badge>
                            ) : (
                              <span className="text-gray-500">0</span>
                            )}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>
          )}

          {data.warnings.length > 0 && (
            <Alert>
              <AlertTriangle className="w-4 h-4" />
              <AlertDescription>
                <div className="font-medium mb-2">
                  {data.warnings.length} warning{data.warnings.length === 1 ? '' : 's'}
                </div>
                <ul className="list-disc list-inside text-sm space-y-1">
                  {data.warnings.map((w, i) => (
                    <li key={i} className="text-gray-300">{w}</li>
                  ))}
                </ul>
              </AlertDescription>
            </Alert>
          )}

          {data.warnings.length === 0 && (
            <Alert>
              <CheckCircle2 className="w-4 h-4 text-green-500" />
              <AlertDescription>File parsed cleanly with no warnings.</AlertDescription>
            </Alert>
          )}
        </>
      )}
    </div>
  );
}
