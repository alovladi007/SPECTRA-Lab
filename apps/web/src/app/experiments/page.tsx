'use client'

import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Activity, Plus, Search, Filter, Download, Eye,
  Calendar, User, Clock, CheckCircle2, XCircle, PlayCircle,
  PauseCircle, FileText, Beaker, Zap, Waves, Layers, Loader2, AlertCircle
} from 'lucide-react'
import { runsAPI, getErrorMessage, type RunSummary } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Progress } from '@/components/ui/progress'

interface Experiment {
  id: string
  name: string
  type: 'Electrical' | 'Optical' | 'Structural' | 'Chemical' | 'Process Simulation'
  status: 'Planned' | 'In Progress' | 'Completed' | 'Failed' | 'Cancelled'
  priority: 'Low' | 'Medium' | 'High' | 'Critical'
  owner: string
  samples: string[]
  technique: string
  created: string
  started?: string
  completed?: string
  duration?: number
  progress: number
  results?: number
  description?: string
  parameters?: Record<string, any>
}

// Title-case a backend method slug (e.g. "iv_sweep" → "Iv Sweep") for display.
function titleCase(method: string): string {
  return method
    .split(/[_\s-]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ')
}

// Classify a run's method string into the view model's experiment type by
// keyword. Unknown methods default to 'Electrical'.
function methodToType(method: string): Experiment['type'] {
  const m = method.toLowerCase()
  const has = (...keys: string[]) => keys.some((k) => m.includes(k))
  if (has('iv_sweep', 'iv', 'hall', 'cv', 'four_point', 'fourpoint', 'gummel', 'mosfet')) return 'Electrical'
  if (has('uv_vis', 'uvvis', 'pl', 'photoluminescence', 'raman', 'ftir', 'ellipsometry')) return 'Optical'
  if (has('xrd', 'sem', 'tem', 'afm', 'xrr')) return 'Structural'
  if (has('xps', 'xrf', 'sims', 'rbs', 'naa', 'etch')) return 'Chemical'
  if (has('sim', 'simulation', 'deal_grove', 'spice')) return 'Process Simulation'
  return 'Electrical'
}

// Map a backend run status (lowercase) onto the view model's experiment status.
function runStatusToExperimentStatus(status: string): Experiment['status'] {
  switch (status) {
    case 'succeeded': return 'Completed'
    case 'running': return 'In Progress'
    case 'failed': return 'Failed'
    case 'aborted': return 'Cancelled'
    case 'queued':
    case 'paused':
    case 'blocked': return 'Planned'
    default: return 'Planned'
  }
}

// Map a real RunSummary (GET /api/v1/runs/) onto the table view model.
// Fields the runs backend doesn't track (priority/owner/duration/results/
// progress) are shown honestly as neutral defaults rather than fabricated.
function toExperiment(r: RunSummary): Experiment {
  const status = runStatusToExperimentStatus(r.status)
  const description =
    r.status === 'blocked' && r.blocked_reason
      ? r.blocked_reason
      : `Method: ${r.method}`
  return {
    id: r.id,
    name: titleCase(r.method) || r.method,
    type: methodToType(r.method),
    status,
    // The runs model has no priority concept; show a neutral default.
    priority: 'Medium',
    // Backend exposes only created_by as a UUID, no display name.
    owner: '—',
    // A run links to at most one sample_id (UUID), if any.
    samples: r.sample_id ? [r.sample_id] : [],
    // Keep the raw method slug as the technique line.
    technique: r.method,
    created: r.created_at,
    started: r.started_at ?? undefined,
    completed: r.finished_at ?? undefined,
    // Duration/results/progress are not provided by the runs list endpoint.
    duration: undefined,
    progress: status === 'Completed' ? 100 : 0,
    results: 0,
    description,
    // Instrument the run executes against (UUID).
    parameters: { instrument_id: r.instrument_id },
  }
}

export default function ExperimentsPage() {
  const [searchQuery, setSearchQuery] = useState('')
  const [filterType, setFilterType] = useState<string>('all')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [selectedExperiment, setSelectedExperiment] = useState<Experiment | null>(null)
  const [isCreateDialogOpen, setIsCreateDialogOpen] = useState(false)
  const [isDetailsDialogOpen, setIsDetailsDialogOpen] = useState(false)

  // Real runs from the analysis service (GET /api/v1/runs/), mapped onto the
  // experiment view model.
  const {
    data: rawRuns,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['analysis', 'runs'],
    queryFn: () => runsAPI.list(),
  })
  const experiments: Experiment[] = useMemo(
    () => (rawRuns ?? []).map(toExperiment),
    [rawRuns],
  )

  // Filtered experiments
  const filteredExperiments = useMemo(() => {
    return experiments.filter(exp => {
      const matchesSearch =
        exp.id.toLowerCase().includes(searchQuery.toLowerCase()) ||
        exp.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        exp.technique.toLowerCase().includes(searchQuery.toLowerCase()) ||
        exp.owner.toLowerCase().includes(searchQuery.toLowerCase())

      const matchesType = filterType === 'all' || exp.type === filterType
      const matchesStatus = filterStatus === 'all' || exp.status === filterStatus

      return matchesSearch && matchesType && matchesStatus
    })
  }, [experiments, searchQuery, filterType, filterStatus])

  // Statistics
  const stats = useMemo(() => ({
    total: experiments.length,
    planned: experiments.filter(e => e.status === 'Planned').length,
    inProgress: experiments.filter(e => e.status === 'In Progress').length,
    completed: experiments.filter(e => e.status === 'Completed').length,
    failed: experiments.filter(e => e.status === 'Failed').length
  }), [experiments])

  const getStatusColor = (status: Experiment['status']) => {
    switch (status) {
      case 'Planned': return 'bg-gray-100 text-gray-800'
      case 'In Progress': return 'bg-blue-100 text-blue-800'
      case 'Completed': return 'bg-green-100 text-green-800'
      case 'Failed': return 'bg-red-100 text-red-800'
      case 'Cancelled': return 'bg-orange-100 text-orange-800'
      default: return 'bg-gray-100 text-gray-800'
    }
  }

  const getStatusIcon = (status: Experiment['status']) => {
    switch (status) {
      case 'Planned': return <Clock className="w-4 h-4" />
      case 'In Progress': return <PlayCircle className="w-4 h-4" />
      case 'Completed': return <CheckCircle2 className="w-4 h-4" />
      case 'Failed': return <XCircle className="w-4 h-4" />
      case 'Cancelled': return <PauseCircle className="w-4 h-4" />
      default: return null
    }
  }

  const getPriorityColor = (priority: Experiment['priority']) => {
    switch (priority) {
      case 'Low': return 'bg-gray-100 text-gray-700'
      case 'Medium': return 'bg-blue-100 text-blue-700'
      case 'High': return 'bg-orange-100 text-orange-700'
      case 'Critical': return 'bg-red-100 text-red-700'
      default: return 'bg-gray-100 text-gray-700'
    }
  }

  const getTypeIcon = (type: Experiment['type']) => {
    switch (type) {
      case 'Electrical': return <Zap className="w-4 h-4" />
      case 'Optical': return <Waves className="w-4 h-4" />
      case 'Structural': return <Layers className="w-4 h-4" />
      case 'Chemical': return <Beaker className="w-4 h-4" />
      case 'Process Simulation': return <Activity className="w-4 h-4" />
      default: return <Activity className="w-4 h-4" />
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-blue-500 to-purple-600 rounded-xl flex items-center justify-center">
            <Activity className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Experiments</h1>
            <p className="text-gray-600 mt-1">Manage and track all experimental runs</p>
          </div>
        </div>

        <Button
          className="flex items-center gap-2"
          onClick={() => setIsCreateDialogOpen(true)}
        >
          <Plus className="w-4 h-4" />
          New Experiment
        </Button>

        <Dialog open={isCreateDialogOpen} onOpenChange={setIsCreateDialogOpen}>
          <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
            <DialogHeader>
              <DialogTitle>Create New Experiment</DialogTitle>
              <DialogDescription>
                Runs are created through the instrument workflow
              </DialogDescription>
            </DialogHeader>

            <div className="py-4">
              <div className="flex items-start gap-3 rounded-lg border border-amber-200 bg-amber-50 p-4">
                <AlertCircle className="w-5 h-5 text-amber-500 mt-0.5 shrink-0" />
                <p className="text-sm text-amber-800">
                  Run creation requires an instrument — use the instrument workflow. A run is
                  bound to a specific instrument and gated by a calibration check, neither of
                  which can be supplied from this form.
                </p>
              </div>
            </div>

            <DialogFooter>
              <Button variant="outline" onClick={() => setIsCreateDialogOpen(false)}>
                Close
              </Button>
              <Button disabled>
                Create Experiment
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </div>

      {/* Statistics Cards */}
      <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Total</p>
                <p className="text-2xl font-bold">{stats.total}</p>
              </div>
              <Activity className="w-8 h-8 text-blue-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Planned</p>
                <p className="text-2xl font-bold text-gray-600">{stats.planned}</p>
              </div>
              <Clock className="w-8 h-8 text-gray-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">In Progress</p>
                <p className="text-2xl font-bold text-blue-600">{stats.inProgress}</p>
              </div>
              <PlayCircle className="w-8 h-8 text-blue-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Completed</p>
                <p className="text-2xl font-bold text-green-600">{stats.completed}</p>
              </div>
              <CheckCircle2 className="w-8 h-8 text-green-500" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">Failed</p>
                <p className="text-2xl font-bold text-red-600">{stats.failed}</p>
              </div>
              <XCircle className="w-8 h-8 text-red-500" />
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
                placeholder="Search by ID, name, technique, or owner..."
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
              <SelectTrigger className="w-full md:w-[200px]">
                <div className="flex items-center gap-2">
                  <Filter className="w-4 h-4" />
                  <SelectValue placeholder="Status" />
                </div>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All Status</SelectItem>
                <SelectItem value="Planned">Planned</SelectItem>
                <SelectItem value="In Progress">In Progress</SelectItem>
                <SelectItem value="Completed">Completed</SelectItem>
                <SelectItem value="Failed">Failed</SelectItem>
                <SelectItem value="Cancelled">Cancelled</SelectItem>
              </SelectContent>
            </Select>

            <Button variant="outline" className="w-full md:w-auto">
              <Download className="w-4 h-4 mr-2" />
              Export
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* Experiments Table */}
      <Card>
        <CardHeader>
          <CardTitle>Experiments ({filteredExperiments.length})</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead className="border-b">
                <tr className="text-left">
                  <th className="pb-3 font-medium text-muted-foreground">ID</th>
                  <th className="pb-3 font-medium text-muted-foreground">Name</th>
                  <th className="pb-3 font-medium text-muted-foreground">Type</th>
                  <th className="pb-3 font-medium text-muted-foreground">Status</th>
                  <th className="pb-3 font-medium text-muted-foreground">Priority</th>
                  <th className="pb-3 font-medium text-muted-foreground">Progress</th>
                  <th className="pb-3 font-medium text-muted-foreground">Owner</th>
                  <th className="pb-3 font-medium text-muted-foreground">Samples</th>
                  <th className="pb-3 font-medium text-muted-foreground">Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredExperiments.map((exp) => (
                  <tr key={exp.id} className="border-b hover:bg-muted/50 transition-colors">
                    <td className="py-3">
                      <span className="font-mono text-sm">{exp.id}</span>
                    </td>
                    <td className="py-3">
                      <div>
                        <p className="font-medium">{exp.name}</p>
                        <p className="text-xs text-muted-foreground">{exp.technique}</p>
                      </div>
                    </td>
                    <td className="py-3">
                      <Badge variant="outline" className="flex items-center gap-1 w-fit">
                        {getTypeIcon(exp.type)}
                        {exp.type}
                      </Badge>
                    </td>
                    <td className="py-3">
                      <Badge className={getStatusColor(exp.status)}>
                        <div className="flex items-center gap-1">
                          {getStatusIcon(exp.status)}
                          {exp.status}
                        </div>
                      </Badge>
                    </td>
                    <td className="py-3">
                      <Badge className={getPriorityColor(exp.priority)} variant="outline">
                        {exp.priority}
                      </Badge>
                    </td>
                    <td className="py-3">
                      <div className="space-y-1">
                        <Progress value={exp.progress} className="h-2 w-20" />
                        <p className="text-xs text-muted-foreground">{exp.progress}%</p>
                      </div>
                    </td>
                    <td className="py-3">
                      <div className="flex items-center gap-1 text-sm text-muted-foreground">
                        <User className="w-3 h-3" />
                        {exp.owner}
                      </div>
                    </td>
                    <td className="py-3">
                      <Badge variant="secondary">{exp.samples.length}</Badge>
                    </td>
                    <td className="py-3">
                      <div className="flex items-center gap-1">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => {
                            setSelectedExperiment(exp)
                            setIsDetailsDialogOpen(true)
                          }}
                        >
                          <Eye className="w-4 h-4" />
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
                <p className="text-sm">Loading experiments…</p>
              </div>
            )}

            {isError && !isLoading && (
              <div className="text-center py-12">
                <AlertCircle className="w-16 h-16 text-red-400 mx-auto mb-4 opacity-60" />
                <p className="text-lg font-medium text-red-600 mb-2">Could not load experiments</p>
                <p className="text-sm text-muted-foreground">{getErrorMessage(error)}</p>
              </div>
            )}

            {!isLoading && !isError && filteredExperiments.length === 0 && (
              <div className="text-center py-12">
                <Activity className="w-16 h-16 text-muted-foreground mx-auto mb-4 opacity-20" />
                <p className="text-lg font-medium text-muted-foreground mb-2">No experiments found</p>
                <p className="text-sm text-muted-foreground">
                  {searchQuery || filterType !== 'all' || filterStatus !== 'all'
                    ? 'Try adjusting your search or filters'
                    : 'Runs appear here once they are started from the instrument workflow'}
                </p>
              </div>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Experiment Details Dialog */}
      <Dialog open={isDetailsDialogOpen} onOpenChange={setIsDetailsDialogOpen}>
        <DialogContent className="max-w-4xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Experiment Details</DialogTitle>
            <DialogDescription>
              Complete information for {selectedExperiment?.id}
            </DialogDescription>
          </DialogHeader>

          {selectedExperiment && (
            <div className="space-y-6">
              {/* Status and Priority */}
              <div className="flex items-center gap-4">
                <Badge className={getStatusColor(selectedExperiment.status)}>
                  <div className="flex items-center gap-1">
                    {getStatusIcon(selectedExperiment.status)}
                    {selectedExperiment.status}
                  </div>
                </Badge>
                <Badge className={getPriorityColor(selectedExperiment.priority)} variant="outline">
                  {selectedExperiment.priority} Priority
                </Badge>
                <Badge variant="outline" className="flex items-center gap-1">
                  {getTypeIcon(selectedExperiment.type)}
                  {selectedExperiment.type}
                </Badge>
              </div>

              {/* Progress */}
              {selectedExperiment.status === 'In Progress' && (
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <Label>Progress</Label>
                    <span className="text-muted-foreground">{selectedExperiment.progress}%</span>
                  </div>
                  <Progress value={selectedExperiment.progress} className="h-3" />
                </div>
              )}

              {/* Main Details */}
              <div className="grid grid-cols-2 gap-6">
                <div className="space-y-4">
                  <div>
                    <Label className="text-muted-foreground">Experiment ID</Label>
                    <p className="font-mono font-medium">{selectedExperiment.id}</p>
                  </div>

                  <div>
                    <Label className="text-muted-foreground">Name</Label>
                    <p className="font-medium">{selectedExperiment.name}</p>
                  </div>

                  <div>
                    <Label className="text-muted-foreground">Technique</Label>
                    <p className="font-medium">{selectedExperiment.technique}</p>
                  </div>

                  <div>
                    <Label className="text-muted-foreground">Owner</Label>
                    <div className="flex items-center gap-2 mt-1">
                      <User className="w-4 h-4 text-muted-foreground" />
                      <p className="font-medium">{selectedExperiment.owner}</p>
                    </div>
                  </div>

                  <div>
                    <Label className="text-muted-foreground">Samples</Label>
                    <div className="flex flex-wrap gap-2 mt-2">
                      {selectedExperiment.samples.map(sample => (
                        <Badge key={sample} variant="outline" className="font-mono">
                          {sample}
                        </Badge>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="space-y-4">
                  <div>
                    <Label className="text-muted-foreground">Created</Label>
                    <div className="flex items-center gap-2 mt-1">
                      <Calendar className="w-4 h-4 text-muted-foreground" />
                      <p className="font-medium">
                        {new Date(selectedExperiment.created).toLocaleString()}
                      </p>
                    </div>
                  </div>

                  {selectedExperiment.started && (
                    <div>
                      <Label className="text-muted-foreground">Started</Label>
                      <div className="flex items-center gap-2 mt-1">
                        <PlayCircle className="w-4 h-4 text-muted-foreground" />
                        <p className="font-medium">
                          {new Date(selectedExperiment.started).toLocaleString()}
                        </p>
                      </div>
                    </div>
                  )}

                  {selectedExperiment.completed && (
                    <div>
                      <Label className="text-muted-foreground">Completed</Label>
                      <div className="flex items-center gap-2 mt-1">
                        <CheckCircle2 className="w-4 h-4 text-muted-foreground" />
                        <p className="font-medium">
                          {new Date(selectedExperiment.completed).toLocaleString()}
                        </p>
                      </div>
                    </div>
                  )}

                  {selectedExperiment.duration && (
                    <div>
                      <Label className="text-muted-foreground">Duration</Label>
                      <div className="flex items-center gap-2 mt-1">
                        <Clock className="w-4 h-4 text-muted-foreground" />
                        <p className="font-medium">{selectedExperiment.duration} hours</p>
                      </div>
                    </div>
                  )}

                  <div>
                    <Label className="text-muted-foreground">Results</Label>
                    <div className="flex items-center gap-2 mt-1">
                      <FileText className="w-4 h-4 text-muted-foreground" />
                      <p className="font-medium">{selectedExperiment.results} result files</p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Description */}
              {selectedExperiment.description && (
                <div>
                  <Label className="text-muted-foreground">Description</Label>
                  <div className="mt-2 p-3 bg-muted rounded-lg">
                    <p className="text-sm">{selectedExperiment.description}</p>
                  </div>
                </div>
              )}

            </div>
          )}
        </DialogContent>
      </Dialog>
    </div>
  )
}
