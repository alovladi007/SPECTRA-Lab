'use client'

import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  BarChart3, Search, Filter, Download, Eye, TrendingUp,
  Calendar, FileText, Activity, Zap, Waves, Layers, Beaker, Loader2, AlertCircle
} from 'lucide-react'
import { resultsAPI, getErrorMessage, type ResultSummary } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

// View model the table/dialog renders. Backed by the real analysis Result shape
// (GET /api/v1/results/). Fields the backend does not track (operator, sample
// reference, file size, data points, free-form notes) are shown honestly as
// "—"/0 rather than fabricated. A stored result simply exists, so there is no
// validity/review state: every result maps to 'Valid'.
interface Result {
  id: string
  runId: string
  name: string
  resultType: string
  type: 'Electrical' | 'Optical' | 'Structural' | 'Chemical' | 'Process Simulation'
  operator: string
  createdAt: string
  metrics: Record<string, number | string | boolean | null>
  status: 'Valid' | 'Invalid' | 'Pending Review'
  arraysUri: string | null
  imagesUri: string | null
  artifactsUri: string | null
  reportUri: string | null
}

// Classify a backend result_type string into one of the UI categories.
function classifyType(resultType: string): Result['type'] {
  const t = resultType.toLowerCase()
  if (/iv|iv_analysis|hall|cv|four_point|gummel|mosfet|electrical/.test(t)) return 'Electrical'
  if (/optical|uv_vis|pl|photoluminescence|raman|ftir|ellipsometry/.test(t)) return 'Optical'
  if (/xrd|sem|tem|afm|xrr|structural/.test(t)) return 'Structural'
  if (/xps|xrf|sims|rbs|naa|etch|chem/.test(t)) return 'Chemical'
  if (/sim|simulation|deal_grove|spice/.test(t)) return 'Process Simulation'
  return 'Electrical'
}

// Title-case a snake/kebab-cased result_type, e.g. "iv_analysis" -> "Iv Analysis".
function titleCase(raw: string): string {
  if (!raw) return '—'
  return raw
    .split(/[_\-\s]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ')
}

// Map a real ResultSummary onto the table/dialog view model.
function toResult(r: ResultSummary): Result {
  return {
    id: r.id,
    runId: r.run_id,
    name: titleCase(r.result_type),
    resultType: r.result_type || '—',
    type: classifyType(r.result_type || ''),
    // The backend Result model has no operator/author field.
    operator: '—',
    createdAt: r.created_at,
    // A flat key -> value object; rendered dynamically in the details dialog.
    metrics: r.metrics ?? {},
    // The Result model has no validity/review state — a stored result simply
    // exists. Map everything to 'Valid'; never fabricate Invalid/Pending.
    status: 'Valid',
    arraysUri: r.arrays_uri,
    imagesUri: r.images_uri,
    artifactsUri: r.artifacts_uri,
    reportUri: r.report_uri,
  }
}

export default function ResultsPage() {
  const [searchQuery, setSearchQuery] = useState('')
  const [filterType, setFilterType] = useState<string>('all')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [selectedResult, setSelectedResult] = useState<Result | null>(null)
  const [isDetailsDialogOpen, setIsDetailsDialogOpen] = useState(false)

  // Real analysis results through the proxy.
  const {
    data: rawResults,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['analysis', 'results'],
    queryFn: () => resultsAPI.list(),
  })
  const results: Result[] = useMemo(
    () => (rawResults ?? []).map(toResult),
    [rawResults],
  )

  // Filtered results
  const filteredResults = useMemo(() => {
    return results.filter(result => {
      const matchesSearch =
        result.id.toLowerCase().includes(searchQuery.toLowerCase()) ||
        result.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        result.runId.toLowerCase().includes(searchQuery.toLowerCase()) ||
        result.resultType.toLowerCase().includes(searchQuery.toLowerCase())

      const matchesType = filterType === 'all' || result.type === filterType
      const matchesStatus = filterStatus === 'all' || result.status === filterStatus

      return matchesSearch && matchesType && matchesStatus
    })
  }, [results, searchQuery, filterType, filterStatus])

  // Statistics. The backend tracks no validity state (all 'Valid') and no file
  // sizes, so "Pending Review" is always 0 and there is no data-size total.
  const stats = useMemo(() => ({
    total: results.length,
    valid: results.filter(r => r.status === 'Valid').length,
    pending: results.filter(r => r.status === 'Pending Review').length,
    types: new Set(results.map(r => r.type)).size,
  }), [results])

  const handleViewResult = (result: Result) => {
    setSelectedResult(result)
    setIsDetailsDialogOpen(true)
  }

  // Open an artifact/report URI in a new tab when present.
  const openUri = (uri: string | null) => {
    if (uri) window.open(uri, '_blank', 'noopener,noreferrer')
  }

  const getTypeIcon = (type: Result['type']) => {
    switch (type) {
      case 'Electrical': return <Zap className="w-4 h-4" />
      case 'Optical': return <Waves className="w-4 h-4" />
      case 'Structural': return <Layers className="w-4 h-4" />
      case 'Chemical': return <Beaker className="w-4 h-4" />
      case 'Process Simulation': return <Activity className="w-4 h-4" />
      default: return <Activity className="w-4 h-4" />
    }
  }

  const getStatusColor = (status: Result['status']) => {
    switch (status) {
      case 'Valid': return 'bg-green-100 text-green-800'
      case 'Pending Review': return 'bg-yellow-100 text-yellow-800'
      case 'Invalid': return 'bg-red-100 text-red-800'
      default: return 'bg-gray-100 text-gray-800'
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-blue-500 to-purple-600 rounded-xl flex items-center justify-center">
            <BarChart3 className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Results Browser</h1>
            <p className="text-gray-600 mt-1">Browse and analyze measurement results</p>
          </div>
        </div>
      </div>

      {/* Statistics Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Total Results</p>
                <p className="text-2xl font-bold">{stats.total}</p>
              </div>
              <FileText className="w-8 h-8 text-blue-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Valid Results</p>
                <p className="text-2xl font-bold text-green-600">{stats.valid}</p>
              </div>
              <TrendingUp className="w-8 h-8 text-green-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Pending Review</p>
                <p className="text-2xl font-bold text-yellow-600">{stats.pending}</p>
              </div>
              <Activity className="w-8 h-8 text-yellow-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Result Types</p>
                <p className="text-2xl font-bold">{stats.types}</p>
              </div>
              <BarChart3 className="w-8 h-8 text-purple-500" />
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Search and Filters */}
      <Card>
        <CardContent className="pt-6">
          <div className="flex flex-col md:flex-row gap-4">
            <div className="flex-1 relative">
              <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground" />
              <Input
                placeholder="Search by ID, name, run, or type..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-10"
              />
            </div>

            <Select value={filterType} onValueChange={setFilterType}>
              <SelectTrigger className="w-full md:w-[200px]">
                <div className="flex items-center gap-2">
                  <Filter className="w-4 h-4" />
                  <SelectValue placeholder="Type" />
                </div>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All Types</SelectItem>
                <SelectItem value="Electrical">Electrical</SelectItem>
                <SelectItem value="Optical">Optical</SelectItem>
                <SelectItem value="Structural">Structural</SelectItem>
                <SelectItem value="Chemical">Chemical</SelectItem>
                <SelectItem value="Process Simulation">Process Simulation</SelectItem>
              </SelectContent>
            </Select>

            <Select value={filterStatus} onValueChange={setFilterStatus}>
              <SelectTrigger className="w-full md:w-[180px]">
                <div className="flex items-center gap-2">
                  <Filter className="w-4 h-4" />
                  <SelectValue placeholder="Status" />
                </div>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All Status</SelectItem>
                <SelectItem value="Valid">Valid</SelectItem>
                <SelectItem value="Pending Review">Pending Review</SelectItem>
                <SelectItem value="Invalid">Invalid</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </CardContent>
      </Card>

      {/* Results Table */}
      <Card>
        <CardHeader>
          <CardTitle>Results ({filteredResults.length})</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead className="border-b">
                <tr className="text-left">
                  <th className="pb-3 font-medium text-muted-foreground">ID</th>
                  <th className="pb-3 font-medium text-muted-foreground">Name</th>
                  <th className="pb-3 font-medium text-muted-foreground">Run</th>
                  <th className="pb-3 font-medium text-muted-foreground">Type</th>
                  <th className="pb-3 font-medium text-muted-foreground">Result Type</th>
                  <th className="pb-3 font-medium text-muted-foreground">Status</th>
                  <th className="pb-3 font-medium text-muted-foreground">Date</th>
                  <th className="pb-3 font-medium text-muted-foreground">Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredResults.map((result) => (
                  <tr key={result.id} className="border-b hover:bg-muted/50 transition-colors">
                    <td className="py-3">
                      <span className="font-mono text-sm">{result.id.slice(0, 8)}</span>
                    </td>
                    <td className="py-3">
                      <p className="font-medium text-sm">{result.name}</p>
                    </td>
                    <td className="py-3">
                      <Badge variant="outline" className="font-mono text-xs">
                        {result.runId.slice(0, 8)}
                      </Badge>
                    </td>
                    <td className="py-3">
                      <Badge variant="outline" className="flex items-center gap-1 w-fit">
                        {getTypeIcon(result.type)}
                        {result.type}
                      </Badge>
                    </td>
                    <td className="py-3 text-sm">{result.resultType}</td>
                    <td className="py-3">
                      <Badge className={getStatusColor(result.status)}>
                        {result.status}
                      </Badge>
                    </td>
                    <td className="py-3 text-sm text-muted-foreground">
                      {result.createdAt ? result.createdAt.slice(0, 10) : '—'}
                    </td>
                    <td className="py-3">
                      <div className="flex items-center gap-1">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => handleViewResult(result)}
                        >
                          <Eye className="w-4 h-4" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          disabled={!result.artifactsUri && !result.arraysUri}
                          onClick={() => openUri(result.artifactsUri ?? result.arraysUri)}
                        >
                          <Download className="w-4 h-4" />
                        </Button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {isLoading && (
              <div className="text-center py-12 text-muted-foreground">
                <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin" />
                <p className="text-sm">Loading results…</p>
              </div>
            )}

            {isError && !isLoading && (
              <div className="text-center py-12">
                <AlertCircle className="w-16 h-16 text-red-400 mx-auto mb-4 opacity-60" />
                <p className="text-lg font-medium text-red-600 mb-2">Could not load results</p>
                <p className="text-sm text-muted-foreground">{getErrorMessage(error)}</p>
              </div>
            )}

            {!isLoading && !isError && filteredResults.length === 0 && (
              <div className="text-center py-12">
                <BarChart3 className="w-16 h-16 text-muted-foreground mx-auto mb-4 opacity-20" />
                <p className="text-lg font-medium text-muted-foreground mb-2">No results found</p>
                <p className="text-sm text-muted-foreground">
                  {searchQuery || filterType !== 'all' || filterStatus !== 'all'
                    ? 'Try adjusting your search or filters'
                    : 'No measurement results available'}
                </p>
              </div>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Result Details Dialog */}
      <Dialog open={isDetailsDialogOpen} onOpenChange={setIsDetailsDialogOpen}>
        <DialogContent className="max-w-4xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Result Details</DialogTitle>
            <DialogDescription>
              Detailed information for {selectedResult?.id}
            </DialogDescription>
          </DialogHeader>

          {selectedResult && (
            <Tabs defaultValue="overview" className="w-full">
              <TabsList className="grid w-full grid-cols-2">
                <TabsTrigger value="overview">Overview</TabsTrigger>
                <TabsTrigger value="data">Metrics</TabsTrigger>
              </TabsList>

              <TabsContent value="overview" className="space-y-6 mt-4">
                {/* Status Badge */}
                <div className="flex items-center gap-4">
                  <Badge className={getStatusColor(selectedResult.status)}>
                    {selectedResult.status}
                  </Badge>
                  <Badge variant="outline" className="flex items-center gap-1">
                    {getTypeIcon(selectedResult.type)}
                    {selectedResult.type}
                  </Badge>
                </div>

                {/* Main Details */}
                <div className="grid grid-cols-2 gap-6">
                  <div className="space-y-4">
                    <div>
                      <Label className="text-muted-foreground">Result ID</Label>
                      <p className="font-mono font-medium break-all">{selectedResult.id}</p>
                    </div>

                    <div>
                      <Label className="text-muted-foreground">Name</Label>
                      <p className="font-medium">{selectedResult.name}</p>
                    </div>

                    <div>
                      <Label className="text-muted-foreground">Run</Label>
                      <Badge variant="outline" className="font-mono break-all">
                        {selectedResult.runId}
                      </Badge>
                    </div>

                    <div>
                      <Label className="text-muted-foreground">Result Type</Label>
                      <p className="font-medium">{selectedResult.resultType}</p>
                    </div>

                    <div>
                      <Label className="text-muted-foreground">Operator</Label>
                      <p className="font-medium">{selectedResult.operator}</p>
                    </div>
                  </div>

                  <div className="space-y-4">
                    <div>
                      <Label className="text-muted-foreground">Created</Label>
                      <div className="flex items-center gap-2 mt-1">
                        <Calendar className="w-4 h-4 text-muted-foreground" />
                        <p className="font-medium">
                          {selectedResult.createdAt
                            ? new Date(selectedResult.createdAt).toLocaleString()
                            : '—'}
                        </p>
                      </div>
                    </div>

                    <div>
                      <Label className="text-muted-foreground">Artifacts</Label>
                      <div className="mt-2 space-y-1 text-sm">
                        <UriRow label="Arrays" uri={selectedResult.arraysUri} onOpen={openUri} />
                        <UriRow label="Images" uri={selectedResult.imagesUri} onOpen={openUri} />
                        <UriRow label="Artifacts" uri={selectedResult.artifactsUri} onOpen={openUri} />
                        <UriRow label="Report" uri={selectedResult.reportUri} onOpen={openUri} />
                      </div>
                    </div>
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="data" className="space-y-4 mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Metrics</CardTitle>
                  </CardHeader>
                  <CardContent>
                    {Object.keys(selectedResult.metrics).length === 0 ? (
                      <p className="text-sm text-muted-foreground">
                        No metrics recorded for this result.
                      </p>
                    ) : (
                      <div className="grid grid-cols-2 gap-4">
                        {Object.entries(selectedResult.metrics).map(([key, value]) => (
                          <div key={key} className="p-4 border rounded-lg">
                            <Label className="text-muted-foreground text-sm break-all">{key}</Label>
                            <p className="text-2xl font-bold mt-2 break-all">
                              {value === null
                                ? '—'
                                : typeof value === 'number'
                                  ? value.toLocaleString(undefined, { maximumFractionDigits: 4 })
                                  : String(value)}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </CardContent>
                </Card>
              </TabsContent>
            </Tabs>
          )}

          <div className="flex justify-between pt-4 border-t">
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={!selectedResult?.arraysUri && !selectedResult?.artifactsUri}
                onClick={() => openUri(selectedResult?.arraysUri ?? selectedResult?.artifactsUri ?? null)}
              >
                <Download className="w-4 h-4 mr-2" />
                Download Raw Data
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={!selectedResult?.reportUri}
                onClick={() => openUri(selectedResult?.reportUri ?? null)}
              >
                <FileText className="w-4 h-4 mr-2" />
                Open Report
              </Button>
            </div>
            <Button variant="outline" size="sm" onClick={() => setIsDetailsDialogOpen(false)}>
              Close
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  )
}

// A single artifact URI row: a clickable download when present, otherwise "—".
function UriRow({
  label,
  uri,
  onOpen,
}: {
  label: string
  uri: string | null
  onOpen: (uri: string | null) => void
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-muted-foreground">{label}:</span>
      {uri ? (
        <button
          type="button"
          onClick={() => onOpen(uri)}
          className="flex items-center gap-1 font-medium text-blue-600 hover:underline"
        >
          <Download className="w-3 h-3" />
          Download
        </button>
      ) : (
        <span className="font-medium text-muted-foreground">—</span>
      )}
    </div>
  )
}
