'use client'

import { useState } from 'react'
import { Download, FileJson, Table as TableIcon, AlertCircle, Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from '@/components/ui/select'
import {
  Table, TableHeader, TableBody, TableHead, TableRow, TableCell,
} from '@/components/ui/table'
import { limsAPI, runsAPI, resultsAPI, getErrorMessage } from '@/lib/api-client'

type DatasetKey = 'samples' | 'runs' | 'results'
type FormatKey = 'csv' | 'json'

type Row = Record<string, unknown>

// Each fetcher returns the concrete typed array from its real API client; we
// widen to `unknown[]` here (always safe) and normalize to Row[] at runtime,
// avoiding an unsound object-to-index-signature cast.
const DATASETS: Record<DatasetKey, { label: string; fetch: () => Promise<unknown[]> }> = {
  samples: { label: 'Samples', fetch: () => limsAPI.samples.list() },
  runs: { label: 'Runs', fetch: () => runsAPI.list() },
  results: { label: 'Results', fetch: () => resultsAPI.list() },
}

/** Coerce an API payload into an array of plain object rows, dropping any
 *  non-object entries so serialization never sees an unexpected shape. */
function toRows(payload: unknown): Row[] {
  if (!Array.isArray(payload)) return []
  return payload.filter(
    (item): item is Row => typeof item === 'object' && item !== null,
  )
}

/** Render a single cell value as a flat string. Nested objects/arrays
 *  (e.g. a result's `metrics`) are JSON-stringified rather than dropped, so
 *  no data is silently lost and serialization never throws. */
function cellToString(value: unknown): string {
  if (value === null || value === undefined) return ''
  if (typeof value === 'object') {
    try {
      return JSON.stringify(value)
    } catch {
      return String(value)
    }
  }
  return String(value)
}

/** Quote/escape a CSV field per RFC 4180 when it contains a comma, quote,
 *  CR or LF; otherwise return it as-is. */
function csvEscape(field: string): string {
  if (/[",\r\n]/.test(field)) {
    return `"${field.replace(/"/g, '""')}"`
  }
  return field
}

/** Build the column set from the union of keys across all rows (preserving
 *  first-seen order), then emit a header row + one row per record. Empty
 *  input yields a single honest "no rows" marker rather than an empty file. */
function toCSV(rows: Row[]): string {
  if (rows.length === 0) return 'no rows'
  const columns: string[] = []
  const seen = new Set<string>()
  for (const row of rows) {
    for (const key of Object.keys(row)) {
      if (!seen.has(key)) {
        seen.add(key)
        columns.push(key)
      }
    }
  }
  const lines = [columns.map(csvEscape).join(',')]
  for (const row of rows) {
    lines.push(columns.map((col) => csvEscape(cellToString(row[col]))).join(','))
  }
  return lines.join('\n')
}

function serialize(rows: Row[], format: FormatKey): string {
  if (format === 'json') return JSON.stringify(rows, null, 2)
  return toCSV(rows)
}

function triggerDownload(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  URL.revokeObjectURL(url)
}

export default function DataExportPage() {
  const [dataset, setDataset] = useState<DatasetKey>('samples')
  const [format, setFormat] = useState<FormatKey>('csv')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [rows, setRows] = useState<Row[] | null>(null)
  const [exported, setExported] = useState<{ dataset: DatasetKey; format: FormatKey } | null>(null)

  const handleExport = async () => {
    setLoading(true)
    setError(null)
    try {
      const fetched = await DATASETS[dataset].fetch()
      const safeRows = toRows(fetched)
      setRows(safeRows)
      setExported({ dataset, format })

      const content = serialize(safeRows, format)
      const filename = `${dataset}-${Date.now()}.${format}`
      const mimeType = format === 'json' ? 'application/json' : 'text/csv'
      triggerDownload(content, filename, mimeType)
    } catch (err) {
      setError(getErrorMessage(err))
      setRows(null)
      setExported(null)
    } finally {
      setLoading(false)
    }
  }

  // Preview columns derived the same way as the CSV writer, so the table the
  // user sees matches what gets serialized.
  const previewColumns: string[] = (() => {
    if (!rows || rows.length === 0) return []
    const cols: string[] = []
    const seen = new Set<string>()
    for (const row of rows.slice(0, 5)) {
      for (const key of Object.keys(row)) {
        if (!seen.has(key)) {
          seen.add(key)
          cols.push(key)
        }
      }
    }
    return cols
  })()

  const serializedPreview =
    rows && rows.length > 0 && exported
      ? serialize(rows.slice(0, 5), exported.format)
      : ''

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-blue-500 to-purple-600 rounded-xl flex items-center justify-center">
          <Download className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Data Export</h1>
          <p className="text-gray-600 mt-1">
            Export your real org data to CSV or JSON, serialized in your browser
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Configuration */}
        <Card className="lg:col-span-1">
          <CardHeader>
            <CardTitle>Export your data</CardTitle>
            <CardDescription>
              Pick a dataset and format, then generate &amp; download.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="space-y-2">
              <Label>Dataset</Label>
              <Select
                value={dataset}
                onValueChange={(value) => setDataset(value as DatasetKey)}
                disabled={loading}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="samples">Samples</SelectItem>
                  <SelectItem value="runs">Runs</SelectItem>
                  <SelectItem value="results">Results</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-2">
              <Label>Format</Label>
              <div className="grid grid-cols-2 gap-3">
                <Card
                  role="button"
                  tabIndex={0}
                  aria-pressed={format === 'csv'}
                  className={`cursor-pointer transition-all ${
                    format === 'csv' ? 'border-blue-500 bg-blue-50' : 'hover:border-gray-400'
                  }`}
                  onClick={() => setFormat('csv')}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') setFormat('csv')
                  }}
                >
                  <CardContent className="pt-6">
                    <div className="flex items-center gap-3">
                      <TableIcon className="w-7 h-7 text-blue-500" />
                      <div>
                        <p className="font-semibold">CSV</p>
                        <p className="text-xs text-muted-foreground">Comma-separated</p>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <Card
                  role="button"
                  tabIndex={0}
                  aria-pressed={format === 'json'}
                  className={`cursor-pointer transition-all ${
                    format === 'json' ? 'border-blue-500 bg-blue-50' : 'hover:border-gray-400'
                  }`}
                  onClick={() => setFormat('json')}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') setFormat('json')
                  }}
                >
                  <CardContent className="pt-6">
                    <div className="flex items-center gap-3">
                      <FileJson className="w-7 h-7 text-green-500" />
                      <div>
                        <p className="font-semibold">JSON</p>
                        <p className="text-xs text-muted-foreground">Pretty-printed</p>
                      </div>
                    </div>
                  </CardContent>
                </Card>
              </div>
            </div>

            <Button className="w-full" size="lg" onClick={handleExport} disabled={loading}>
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                  Fetching…
                </>
              ) : (
                <>
                  <Download className="w-4 h-4 mr-2" />
                  Generate &amp; Download
                </>
              )}
            </Button>

            {error && (
              <div className="flex items-start gap-2 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800">
                <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
                <span>{error}</span>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Preview */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Preview</CardTitle>
            <CardDescription>
              {rows === null
                ? 'Run an export to see what will be downloaded.'
                : `${rows.length} row${rows.length === 1 ? '' : 's'} from ${
                    exported ? DATASETS[exported.dataset].label : DATASETS[dataset].label
                  }${rows.length > 5 ? ' (showing first 5)' : ''}`}
            </CardDescription>
          </CardHeader>
          <CardContent>
            {rows === null && (
              <p className="text-sm text-muted-foreground py-8 text-center">
                No data fetched yet.
              </p>
            )}

            {rows !== null && rows.length === 0 && (
              <div className="flex items-center gap-2 py-8 justify-center text-sm text-muted-foreground">
                <AlertCircle className="w-4 h-4" />
                0 rows — nothing to export yet.
              </div>
            )}

            {rows !== null && rows.length > 0 && (
              <div className="space-y-4">
                {exported && (
                  <Badge variant="outline" className="uppercase">
                    {exported.format}
                  </Badge>
                )}
                <div className="overflow-x-auto rounded-md border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        {previewColumns.map((col) => (
                          <TableHead key={col} className="whitespace-nowrap">
                            {col}
                          </TableHead>
                        ))}
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {rows.slice(0, 5).map((row, i) => (
                        <TableRow key={i}>
                          {previewColumns.map((col) => (
                            <TableCell
                              key={col}
                              className="max-w-[16rem] truncate font-mono text-xs"
                              title={cellToString(row[col])}
                            >
                              {cellToString(row[col])}
                            </TableCell>
                          ))}
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>

                <div>
                  <Label className="text-muted-foreground text-xs">
                    Serialized preview (first 5 rows)
                  </Label>
                  <pre className="mt-1 max-h-72 overflow-auto rounded-md bg-gray-50 p-3 text-xs">
                    {serializedPreview}
                  </pre>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
