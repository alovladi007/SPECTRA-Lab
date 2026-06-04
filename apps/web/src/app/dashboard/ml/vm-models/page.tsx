'use client'

/**
 * VM MODEL REGISTRY
 *
 * Wired to the real VM model registry via
 * GET /api/v1/explainability/available-models (vmRegistryAPI.list).
 *
 * The registry is the only backend source of truth here. It currently returns
 * an empty set, so this page renders a real empty state rather than fabricated
 * models. There is no training endpoint wired, so the legacy mock train /
 * deploy / delete actions were removed — a read-only "view" action is kept.
 */

import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Brain, Search, AlertCircle, Loader2, Eye, Activity,
} from 'lucide-react'
import { vmRegistryAPI, getErrorMessage, type VMModelInfo } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'

// View model the page renders. Backed by the real VMModelInfo registry shape.
// Fields the legacy mock invented with no backend source (accuracy curves,
// training history, deployment / prediction counts, drift flags) are dropped —
// only what the registry actually exposes is shown.
interface VMModel {
  id: string
  name: string
  version: string
  type: string
  status: string
  target: string
  metrics: Record<string, number> | null
}

// Map a real VMModelInfo onto the page view model.
function toVMModel(m: VMModelInfo): VMModel {
  return {
    id: m.model_id,
    name: m.name,
    version: m.version,
    type: m.model_type,
    status: m.status,
    target: m.target_variable,
    metrics: m.metrics,
  }
}

function statusColor(status: string): string {
  switch (status.toLowerCase()) {
    case 'deployed': return 'bg-green-100 text-green-700'
    case 'ready': return 'bg-blue-100 text-blue-700'
    case 'training': return 'bg-amber-100 text-amber-700'
    case 'failed': return 'bg-red-100 text-red-700'
    default: return 'bg-gray-100 text-gray-700'
  }
}

function formatMetric(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : '—'
}

export default function VMModelsPage() {
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedModel, setSelectedModel] = useState<VMModel | null>(null)
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)

  // Real models from the VM registry.
  const {
    data,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['ml', 'vm-registry'],
    queryFn: () => vmRegistryAPI.list(),
  })

  const models: VMModel[] = useMemo(
    () => (data?.models ?? []).map(toVMModel),
    [data],
  )

  const total = data?.total ?? 0
  const backendMessage = data?.message ?? null

  const filteredModels = useMemo(() => {
    const q = searchQuery.toLowerCase()
    return models.filter(m =>
      m.name.toLowerCase().includes(q) ||
      m.id.toLowerCase().includes(q) ||
      m.type.toLowerCase().includes(q) ||
      m.target.toLowerCase().includes(q),
    )
  }, [models, searchQuery])

  const stats = useMemo(() => ({
    total: models.length,
    deployed: models.filter(m => m.status.toLowerCase() === 'deployed').length,
    ready: models.filter(m => m.status.toLowerCase() === 'ready').length,
  }), [models])

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-4">
            <div className="w-12 h-12 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-xl flex items-center justify-center">
              <Brain className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-gray-900">Virtual Metrology Models</h1>
              <p className="text-gray-600 mt-1">Trained models registered in the VM registry (read-only)</p>
            </div>
          </div>
        </div>

        {/* Statistics */}
        <div className="grid grid-cols-3 gap-4">
          <Card className="p-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600">Total Models</p>
                <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
              </div>
              <Activity className="w-8 h-8 text-gray-400" />
            </div>
          </Card>
          <Card className="p-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600">Deployed</p>
                <p className="text-2xl font-bold text-green-600">{stats.deployed}</p>
              </div>
              <Brain className="w-8 h-8 text-green-500" />
            </div>
          </Card>
          <Card className="p-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600">Ready</p>
                <p className="text-2xl font-bold text-blue-600">{stats.ready}</p>
              </div>
              <Brain className="w-8 h-8 text-blue-500" />
            </div>
          </Card>
        </div>

        {/* Search */}
        <div className="bg-white rounded-lg border border-gray-200 p-4">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <Input
              placeholder="Search models by name, ID, type, or target…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-10"
            />
          </div>
        </div>

        {/* Loading state */}
        {isLoading && (
          <div className="text-center py-12 text-gray-500">
            <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin" />
            <p className="text-sm">Loading models…</p>
          </div>
        )}

        {/* Error state */}
        {isError && !isLoading && (
          <div className="text-center py-12">
            <AlertCircle className="w-16 h-16 text-red-400 mx-auto mb-4 opacity-60" />
            <h3 className="text-lg font-medium text-red-600 mb-2">Could not load models</h3>
            <p className="text-gray-600">{getErrorMessage(error)}</p>
          </div>
        )}

        {/* Models list */}
        {!isLoading && !isError && filteredModels.length > 0 && (
          <div className="grid grid-cols-1 gap-4">
            {filteredModels.map((model) => (
              <Card key={model.id} className="p-6 hover:shadow-lg transition-shadow">
                <div className="flex items-start justify-between">
                  <div className="flex-1">
                    <div className="flex items-center gap-3 mb-3">
                      <h3 className="text-lg font-semibold text-gray-900">{model.name}</h3>
                      <Badge className={statusColor(model.status)}>{model.status}</Badge>
                      <Badge variant="outline">v{model.version}</Badge>
                    </div>

                    <div className="grid grid-cols-4 gap-4 text-sm">
                      <div>
                        <p className="text-gray-600">Model ID</p>
                        <p className="font-medium text-gray-900 font-mono">{model.id}</p>
                      </div>
                      <div>
                        <p className="text-gray-600">Type</p>
                        <p className="font-medium text-gray-900">{model.type}</p>
                      </div>
                      <div>
                        <p className="text-gray-600">Target Variable</p>
                        <p className="font-medium text-gray-900">{model.target}</p>
                      </div>
                      <div>
                        <p className="text-gray-600">Metrics</p>
                        <p className="font-medium text-gray-900">
                          {model.metrics && Object.keys(model.metrics).length > 0
                            ? `${Object.keys(model.metrics).length} tracked`
                            : '—'}
                        </p>
                      </div>
                    </div>

                    {/* Render metrics dynamically (may be null). */}
                    {model.metrics && Object.keys(model.metrics).length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-2">
                        {Object.entries(model.metrics).map(([key, value]) => (
                          <span
                            key={key}
                            className="px-2 py-1 bg-gray-50 border border-gray-200 rounded text-xs text-gray-700"
                          >
                            <span className="text-gray-500">{key}:</span>{' '}
                            <span className="font-medium">{formatMetric(value)}</span>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="flex gap-2 ml-4">
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => {
                        setSelectedModel(model)
                        setShowDetailsDialog(true)
                      }}
                    >
                      <Eye className="w-4 h-4" />
                    </Button>
                  </div>
                </div>
              </Card>
            ))}
          </div>
        )}

        {/* Empty state — registry returns total === 0. Show the backend message. */}
        {!isLoading && !isError && filteredModels.length === 0 && (
          <div className="text-center py-12">
            <Brain className="w-16 h-16 text-gray-300 mx-auto mb-4" />
            <h3 className="text-lg font-medium text-gray-900 mb-2">
              {searchQuery && models.length > 0 ? 'No models match your search' : 'No trained models'}
            </h3>
            <p className="text-gray-600">
              {searchQuery && models.length > 0
                ? 'Try a different search term.'
                : total === 0
                  ? (backendMessage ?? 'No trained models in the VM registry yet — train one via AutoML.')
                  : 'No trained models in the VM registry yet — train one via AutoML.'}
            </p>
          </div>
        )}
      </div>

      {/* Details Dialog (view only) */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Model Details</DialogTitle>
          </DialogHeader>

          {selectedModel && (
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                <h2 className="text-2xl font-bold text-gray-900">{selectedModel.name}</h2>
                <Badge className={statusColor(selectedModel.status)}>{selectedModel.status}</Badge>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <Label className="text-gray-600">Model ID</Label>
                  <p className="font-medium font-mono">{selectedModel.id}</p>
                </div>
                <div>
                  <Label className="text-gray-600">Version</Label>
                  <p className="font-medium">v{selectedModel.version}</p>
                </div>
                <div>
                  <Label className="text-gray-600">Type</Label>
                  <p className="font-medium">{selectedModel.type}</p>
                </div>
                <div>
                  <Label className="text-gray-600">Status</Label>
                  <p className="font-medium">{selectedModel.status}</p>
                </div>
                <div>
                  <Label className="text-gray-600">Target Variable</Label>
                  <p className="font-medium">{selectedModel.target}</p>
                </div>
              </div>

              <div>
                <Label className="text-gray-600">Metrics</Label>
                {selectedModel.metrics && Object.keys(selectedModel.metrics).length > 0 ? (
                  <div className="mt-2 grid grid-cols-2 gap-2">
                    {Object.entries(selectedModel.metrics).map(([key, value]) => (
                      <div
                        key={key}
                        className="flex items-center justify-between px-3 py-2 bg-gray-50 rounded-lg text-sm"
                      >
                        <span className="text-gray-600">{key}</span>
                        <span className="font-medium">{formatMetric(value)}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="font-medium mt-1">—</p>
                )}
              </div>

              <p className="text-xs text-gray-500 pt-2 border-t border-gray-100">
                Only registry-tracked fields are shown. Accuracy curves, training
                history and deployment counts are not exposed by the registry.
              </p>
            </div>
          )}

          <DialogFooter>
            <Button onClick={() => setShowDetailsDialog(false)}>Close</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
