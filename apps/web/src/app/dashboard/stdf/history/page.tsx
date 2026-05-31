'use client';

import { authHeader } from '@/lib/api-client';
/**
 * STDF Import History
 * -------------------
 * Paginated list of past STDF uploads for the operator's org.
 * Backed by GET /api/v1/stdf/imports?limit=&offset=&lot_id= from PR #31.
 *
 * Tenant isolation is enforced by Postgres RLS — the API only returns
 * rows the session's org GUC is allowed to see, so this page is safe
 * to render without a client-side ACL.
 */

import { useEffect, useState, useCallback } from 'react';
import Link from 'next/link';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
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
import { AlertTriangle, ChevronLeft, ChevronRight, Search, X } from 'lucide-react';

// ---------------------------------------------------------------------------
// Response types — mirror the STDFImportSummaryItem / STDFImportListResponse
// schemas in services/analysis/app/routers/stdf.py
// ---------------------------------------------------------------------------

interface STDFImportSummary {
  id: string;
  filename: string;
  size_bytes: number;
  lot_id: string | null;
  part_typ: string | null;
  tstr_typ: string | null;
  total_dut: number;
  passed: number;
  failed: number;
  yield_pct: number;
  unknown_record_count: number;
  created_at: string | null;
}

interface STDFListResponse {
  items: STDFImportSummary[];
  total: number;
  limit: number;
  offset: number;
}

const PAGE_SIZE = 25;

// Yield-tier coloring — same operations convention used elsewhere in the
// STDF UI. ≥90 is "happy yield", 70-90 is "review", <70 is "bad lot".
const yieldColor = (pct: number): string => {
  if (pct >= 90) return 'text-emerald-500';
  if (pct >= 70) return 'text-yellow-500';
  return 'text-red-500';
};

const formatBytes = (b: number): string => {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(2)} MB`;
};

const formatRelativeTime = (iso: string | null): string => {
  if (!iso) return '—';
  const then = new Date(iso).getTime();
  if (isNaN(then)) return iso;
  const ms = Date.now() - then;
  const s = Math.floor(ms / 1000);
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  if (d < 30) return `${d}d ago`;
  return new Date(iso).toLocaleDateString();
};

export default function STDFHistoryPage() {
  const [data, setData] = useState<STDFListResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [offset, setOffset] = useState(0);
  const [lotFilter, setLotFilter] = useState('');
  const [appliedLot, setAppliedLot] = useState('');

  const fetchPage = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        limit: String(PAGE_SIZE),
        offset: String(offset),
      });
      if (appliedLot) params.set('lot_id', appliedLot);
      const res = await fetch(`/api/v1/stdf/imports?${params.toString()}`, {
        headers: authHeader(),
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(
          detail?.detail || `Fetch failed: HTTP ${res.status}`
        );
      }
      setData((await res.json()) as STDFListResponse);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, [offset, appliedLot]);

  useEffect(() => {
    fetchPage();
  }, [fetchPage]);

  const applyFilter = () => {
    setOffset(0);
    setAppliedLot(lotFilter);
  };

  const clearFilter = () => {
    setLotFilter('');
    setAppliedLot('');
    setOffset(0);
  };

  const total = data?.total ?? 0;
  const items = data?.items ?? [];
  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">STDF Import History</h1>
        <p className="text-gray-400 text-sm mt-1">
          Past uploads for your organization. Click any row for the full
          yield + parametric + wafer-map breakdown.
        </p>
      </div>

      {/* Filter */}
      <Card>
        <CardContent className="pt-6">
          <div className="flex gap-2 items-center">
            <div className="flex-1 relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-500" />
              <Input
                placeholder="Filter by lot id…"
                value={lotFilter}
                onChange={(e) => setLotFilter(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && applyFilter()}
                className="pl-9"
              />
            </div>
            <Button onClick={applyFilter} disabled={loading}>
              Filter
            </Button>
            {appliedLot && (
              <Button variant="outline" onClick={clearFilter}>
                <X className="w-4 h-4 mr-1" /> clear
              </Button>
            )}
          </div>
          {appliedLot && (
            <p className="text-xs text-gray-400 mt-2">
              Active filter: <span className="font-mono">lot_id = {appliedLot}</span>
            </p>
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

      {/* Table */}
      <Card>
        <CardHeader>
          <CardTitle>Imports</CardTitle>
          <CardDescription>
            {loading
              ? 'Loading…'
              : total === 0
                ? 'No imports yet — head to STDF Import to upload your first .stdf file.'
                : `${total} import${total === 1 ? '' : 's'} total`}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>When</TableHead>
                  <TableHead>Filename</TableHead>
                  <TableHead>Lot</TableHead>
                  <TableHead>Part</TableHead>
                  <TableHead>Tester</TableHead>
                  <TableHead className="text-right">N</TableHead>
                  <TableHead className="text-right">Yield</TableHead>
                  <TableHead className="text-right">Size</TableHead>
                  <TableHead className="text-right">Warnings</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {items.map((it) => (
                  <TableRow key={it.id} className="hover:bg-gray-800/30">
                    <TableCell className="text-gray-400 text-xs whitespace-nowrap">
                      {formatRelativeTime(it.created_at)}
                    </TableCell>
                    <TableCell>
                      <Link
                        href={`/dashboard/stdf/history/${it.id}`}
                        className="text-blue-400 hover:text-blue-300 underline-offset-2 hover:underline truncate max-w-[24ch] inline-block"
                      >
                        {it.filename}
                      </Link>
                    </TableCell>
                    <TableCell className="font-mono text-sm">
                      {it.lot_id || <span className="text-gray-500">—</span>}
                    </TableCell>
                    <TableCell>
                      {it.part_typ || <span className="text-gray-500">—</span>}
                    </TableCell>
                    <TableCell className="text-gray-400">
                      {it.tstr_typ || <span className="text-gray-500">—</span>}
                    </TableCell>
                    <TableCell className="text-right font-mono">
                      {it.total_dut}
                    </TableCell>
                    <TableCell
                      className={`text-right font-mono font-semibold ${yieldColor(it.yield_pct)}`}
                    >
                      {it.yield_pct.toFixed(1)}%
                    </TableCell>
                    <TableCell className="text-right text-gray-400 text-sm">
                      {formatBytes(it.size_bytes)}
                    </TableCell>
                    <TableCell className="text-right">
                      {it.unknown_record_count > 0 ? (
                        <Badge variant="outline">
                          {it.unknown_record_count}
                        </Badge>
                      ) : (
                        <span className="text-gray-500">0</span>
                      )}
                    </TableCell>
                  </TableRow>
                ))}
                {!loading && items.length === 0 && (
                  <TableRow>
                    <TableCell colSpan={9} className="text-center text-gray-500 py-8">
                      {appliedLot
                        ? `No imports match lot_id = ${appliedLot}`
                        : 'No imports yet.'}
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </div>

          {/* Pagination */}
          {total > 0 && (
            <div className="flex items-center justify-between mt-4">
              <p className="text-xs text-gray-400">
                Showing{' '}
                <span className="font-medium text-gray-200">
                  {Math.min(offset + 1, total)}–
                  {Math.min(offset + PAGE_SIZE, total)}
                </span>{' '}
                of <span className="font-medium text-gray-200">{total}</span>
              </p>
              <div className="flex gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                  disabled={!hasPrev || loading}
                >
                  <ChevronLeft className="w-4 h-4" />
                  prev
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                  disabled={!hasNext || loading}
                >
                  next
                  <ChevronRight className="w-4 h-4" />
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
