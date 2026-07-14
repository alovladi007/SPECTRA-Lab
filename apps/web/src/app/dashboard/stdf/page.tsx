'use client';

import { authHeader } from '@/lib/api-client';
/**
 * STDF Import & Analysis
 * ----------------------
 * Drag-drop or pick a Standard Test Data Format file (.stdf) from any
 * production ATE (Teradyne, Advantest, Cohu). The analysis service
 * parses the binary, persists it, and returns yield + parametric Cpk
 * + wafer-map summaries — this page renders them.
 *
 * Backend stack consumed: PRs #28 (parser) + #29 (summary) + #30
 * (HTTP upload) + #31 (persistence). The /trends/* endpoints (PR #32)
 * are wired in follow-ups when this page gets a "history" tab.
 */

import { useState, useRef, useCallback } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { Upload, AlertTriangle, CheckCircle2, FileText, X } from 'lucide-react';

// ---------------------------------------------------------------------------
// Response types (mirror services/analysis/app/routers/stdf.py)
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
  extent: [number, number, number, number]; // [x_min, x_max, y_min, y_max]
  entry_count: number;
  entries: WaferMapEntry[];
}

interface STDFImportResponse {
  import_id: string | null;
  filename: string;
  size_bytes: number;
  parse_duration_ms: number;
  yield_summary: YieldSummary;
  parametric_summaries: ParametricSummary[];
  wafer_map: WaferMap | null;
  unknown_record_count: number;
  warnings: string[];
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const formatNumber = (n: number, digits = 3): string => {
  if (!isFinite(n)) return '—';
  if (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e6) {
    return n.toExponential(digits);
  }
  return n.toFixed(digits);
};

const formatBytes = (b: number): string => {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(2)} MB`;
};

// Cpk colour band — operations use this as a process-capability tier.
const cpkColor = (cpk: number | null): string => {
  if (cpk === null) return 'text-gray-400';
  if (cpk >= 1.67) return 'text-emerald-500'; // world-class
  if (cpk >= 1.33) return 'text-green-500'; // capable
  if (cpk >= 1.0) return 'text-yellow-500'; // marginal
  return 'text-red-500'; // incapable
};

// ---------------------------------------------------------------------------
// Wafer map renderer — SVG grid
// ---------------------------------------------------------------------------

function WaferMapView({ wm }: { wm: WaferMap }) {
  const [xMin, xMax, yMin, yMax] = wm.extent;
  const w = xMax - xMin + 1;
  const h = yMax - yMin + 1;

  // Cell size in pixels — scale to fit ~400px tall, max 24px per cell.
  const cellPx = Math.min(24, Math.floor(400 / Math.max(w, h)));
  const svgW = w * cellPx;
  const svgH = h * cellPx;

  return (
    <div className="flex flex-col items-center">
      <svg
        width={svgW}
        height={svgH}
        className="border border-gray-700"
        viewBox={`0 0 ${svgW} ${svgH}`}
      >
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
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 bg-emerald-500" /> pass
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 bg-red-500" /> fail
        </span>
        <span>extent: ({xMin},{yMin}) → ({xMax},{yMax})</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main page
// ---------------------------------------------------------------------------

export default function STDFImportPage() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<STDFImportResponse | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const onUpload = useCallback(async (selected: File) => {
    setIsUploading(true);
    setError(null);
    setResult(null);
    try {
      const body = new FormData();
      body.append('file', selected);
      const res = await fetch('/api/v1/stdf/imports', {
        method: 'POST',
        headers: authHeader(),
        body,
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(
          detail?.detail || `Upload failed: HTTP ${res.status}`
        );
      }
      const json = (await res.json()) as STDFImportResponse;
      setResult(json);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setIsUploading(false);
    }
  }, []);

  const onDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setIsDragging(false);
      const dropped = event.dataTransfer.files[0];
      if (!dropped) return;
      setFile(dropped);
      onUpload(dropped);
    },
    [onUpload]
  );

  const onPick = useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const picked = event.target.files?.[0];
      if (!picked) return;
      setFile(picked);
      onUpload(picked);
    },
    [onUpload]
  );

  const clear = useCallback(() => {
    setFile(null);
    setResult(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = '';
  }, []);

  // ------------------------------------------------------------------
  // Derived chart data
  // ------------------------------------------------------------------

  const binChartData = result
    ? Object.entries(result.yield_summary.bin_counts)
        .map(([bin, n]) => ({ bin: `Bin ${bin}`, count: n }))
        .sort((a, b) => parseInt(a.bin.split(' ')[1]) - parseInt(b.bin.split(' ')[1]))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">STDF Import</h1>
        <p className="text-gray-400 text-sm mt-1">
          Drag a Standard Test Data Format file from any ATE (Teradyne,
          Advantest, Cohu). The platform parses + persists it, then
          shows yield, parametric Cpk, and the wafer map.
        </p>
      </div>

      {/* Upload zone */}
      <Card>
        <CardContent className="pt-6">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            role="button"
            tabIndex={0}
            aria-label="Upload STDF file"
            className={`
              border-2 border-dashed rounded-lg p-10 text-center cursor-pointer transition-colors
              ${isDragging ? 'border-blue-500 bg-blue-500/5' : 'border-gray-700 hover:border-gray-600'}
            `}
          >
            <Upload className="mx-auto w-10 h-10 text-gray-400 mb-3" />
            <p className="text-sm text-gray-200">
              {isUploading
                ? 'Parsing…'
                : file
                  ? `Selected: ${file.name} (${formatBytes(file.size)})`
                  : 'Drag a .stdf file here or click to browse'}
            </p>
            <p className="text-xs text-gray-500 mt-1">
              Max 100 MB. Larger files need the streaming-import endpoint
              (not enabled in this build).
            </p>
            <input
              ref={inputRef}
              type="file"
              accept=".stdf,.std"
              className="hidden"
              onChange={onPick}
            />
          </div>
          {file && !isUploading && (
            <div className="flex justify-end mt-3">
              <Button variant="outline" size="sm" onClick={clear}>
                <X className="w-4 h-4 mr-1" /> clear
              </Button>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Error */}
      {error && (
        <Alert variant="destructive">
          <AlertTriangle className="w-4 h-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {/* Results */}
      {result && (
        <>
          {/* Provenance + headline yield */}
          <div className="grid gap-6 md:grid-cols-3">
            <Card>
              <CardHeader>
                <CardTitle className="text-sm font-medium text-gray-400">
                  Yield
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold">
                  {result.yield_summary.yield_pct.toFixed(2)}%
                </div>
                <p className="text-xs text-gray-400 mt-1">
                  {result.yield_summary.passed} passed /{' '}
                  {result.yield_summary.total_dut} total
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm font-medium text-gray-400">
                  Lot
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-xl font-semibold truncate">
                  {result.yield_summary.lot_id || '—'}
                </div>
                <p className="text-xs text-gray-400 mt-1">
                  {result.yield_summary.part_typ || '—'} •{' '}
                  {result.yield_summary.tstr_typ || '—'}
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-sm font-medium text-gray-400">
                  File
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-sm flex items-center gap-2 truncate">
                  <FileText className="w-4 h-4" />
                  <span className="truncate">{result.filename}</span>
                </div>
                <p className="text-xs text-gray-400 mt-1">
                  {formatBytes(result.size_bytes)} • parsed in{' '}
                  {result.parse_duration_ms.toFixed(0)} ms
                </p>
                {result.import_id ? (
                  <Badge variant="outline" className="mt-2 font-mono text-xs">
                    {result.import_id.slice(0, 8)}…
                  </Badge>
                ) : (
                  <Badge variant="destructive" className="mt-2">
                    not persisted
                  </Badge>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Bin histogram */}
          {binChartData.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>Bin distribution</CardTitle>
                <CardDescription>
                  hard-bin counts across all parts (
                  {result.yield_summary.total_dut} total)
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
                        contentStyle={{
                          backgroundColor: '#1f2937',
                          border: '1px solid #374151',
                        }}
                      />
                      <Bar dataKey="count" fill="#3b82f6" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Wafer map */}
          {result.wafer_map && (
            <Card>
              <CardHeader>
                <CardTitle>Wafer map</CardTitle>
                <CardDescription>
                  {result.wafer_map.entry_count} dies, pass/fail by hard-bin
                </CardDescription>
              </CardHeader>
              <CardContent>
                <WaferMapView wm={result.wafer_map} />
              </CardContent>
            </Card>
          )}

          {/* Parametric table */}
          {result.parametric_summaries.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>Parametric summary</CardTitle>
                <CardDescription>
                  one row per test number — Cpk colored by capability tier
                  (green ≥ 1.33, yellow ≥ 1.0, red &lt; 1.0)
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
                      {result.parametric_summaries.map((p) => (
                        <TableRow key={p.test_num}>
                          <TableCell className="font-mono">
                            {p.test_num}
                          </TableCell>
                          <TableCell>{p.test_txt || '—'}</TableCell>
                          <TableCell className="text-gray-400">
                            {p.units || '—'}
                          </TableCell>
                          <TableCell className="text-right">{p.count}</TableCell>
                          <TableCell className="text-right font-mono">
                            {formatNumber(p.mean)}
                          </TableCell>
                          <TableCell className="text-right font-mono">
                            {formatNumber(p.std)}
                          </TableCell>
                          <TableCell className="text-right font-mono">
                            {formatNumber(p.min)}
                          </TableCell>
                          <TableCell className="text-right font-mono">
                            {formatNumber(p.max)}
                          </TableCell>
                          <TableCell className="text-right font-mono text-gray-400">
                            {p.lo_limit !== null ? formatNumber(p.lo_limit) : '—'}
                          </TableCell>
                          <TableCell className="text-right font-mono text-gray-400">
                            {p.hi_limit !== null ? formatNumber(p.hi_limit) : '—'}
                          </TableCell>
                          <TableCell
                            className={`text-right font-mono font-semibold ${cpkColor(p.cpk)}`}
                          >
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

          {/* Warnings */}
          {result.warnings.length > 0 && (
            <Alert>
              <AlertTriangle className="w-4 h-4" />
              <AlertDescription>
                <div className="font-medium mb-2">
                  Parsed with {result.warnings.length} warning
                  {result.warnings.length === 1 ? '' : 's'}
                </div>
                <ul className="list-disc list-inside text-sm space-y-1">
                  {result.warnings.map((w, i) => (
                    <li key={i} className="text-gray-300">
                      {w}
                    </li>
                  ))}
                </ul>
              </AlertDescription>
            </Alert>
          )}

          {/* Done indicator */}
          {result.warnings.length === 0 && (
            <Alert>
              <CheckCircle2 className="w-4 h-4 text-green-500" />
              <AlertDescription>
                File parsed cleanly. All {result.parametric_summaries.length}{' '}
                parametric tests extracted across{' '}
                {result.yield_summary.total_dut} parts.
              </AlertDescription>
            </Alert>
          )}
        </>
      )}
    </div>
  );
}
