'use client'

import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Settings, Search, AlertCircle, CheckCircle2, Clock,
  Activity, Eye, Loader2
} from 'lucide-react'
import { processControlAPI, getErrorMessage, type InstrumentSummary } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'

// View model the page renders. Backed by the real instrument-registry shape
// (GET /api/v1/instruments). The list endpoint only exposes id / kind /
// has_visa_address — every other field the legacy mock invented
// (manufacturer, model, serial, calibration dates, usage hours, technician…)
// is NOT tracked by the backend, so it is shown honestly as "—" / 0 rather
// than fabricated.
interface Instrument {
  id: string
  name: string
  type: string
  // The list endpoint carries no live status. We can only say whether the
  // instrument has a VISA address configured ('Online') or not ('Unknown').
  status: 'Online' | 'Unknown'
  manufacturer: string
  model: string
  serialNumber: string
  location: string
  lastCalibration: string
  nextCalibration: string
  lastMaintenance: string
  nextMaintenance: string
  usageHours: number
  technician: string
  notes: string | null
}

// Map a real InstrumentSummary onto the page view model. id/kind/has_visa_address
// are the ONLY real fields; everything else is an honest placeholder.
function toInstrument(i: InstrumentSummary): Instrument {
  return {
    id: i.id,
    // No name field on the backend — derive a label from kind + id.
    name: `${i.kind} ${i.id.slice(0, 8)}`,
    type: i.kind,
    status: i.has_visa_address ? 'Online' : 'Unknown',
    manufacturer: '—',
    model: '—',
    serialNumber: '—',
    location: '—',
    lastCalibration: '—',
    nextCalibration: '—',
    lastMaintenance: '—',
    nextMaintenance: '—',
    usageHours: 0,
    technician: '—',
    notes: null,
  }
}

export default function InstrumentsPage() {
  const [searchQuery, setSearchQuery] = useState('')
  const [filterType, setFilterType] = useState<string>('all')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [selectedInstrument, setSelectedInstrument] = useState<Instrument | null>(null)
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)

  // Real instruments from the process-control service.
  const {
    data: rawInstruments,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['process_control', 'instruments'],
    queryFn: () => processControlAPI.instruments.list(),
  })

  const instruments: Instrument[] = useMemo(
    () => (rawInstruments ?? []).map(toInstrument),
    [rawInstruments],
  )

  // Distinct kinds present, for the type filter.
  const instrumentTypes = useMemo(
    () => Array.from(new Set(instruments.map(i => i.type))).sort(),
    [instruments],
  )

  // Filter instruments
  const filteredInstruments = useMemo(() => instruments.filter(inst => {
    const q = searchQuery.toLowerCase()
    const matchesSearch =
      inst.name.toLowerCase().includes(q) ||
      inst.id.toLowerCase().includes(q) ||
      inst.type.toLowerCase().includes(q)

    const matchesType = filterType === 'all' || inst.type === filterType
    const matchesStatus = filterStatus === 'all' || inst.status === filterStatus

    return matchesSearch && matchesType && matchesStatus
  }), [instruments, searchQuery, filterType, filterStatus])

  // Statistics (honest: only counts we can derive from the real fields).
  const stats = useMemo(() => ({
    total: instruments.length,
    online: instruments.filter(i => i.status === 'Online').length,
    unknown: instruments.filter(i => i.status === 'Unknown').length,
  }), [instruments])

  const getStatusColor = (status: Instrument['status']) => {
    switch (status) {
      case 'Online': return 'bg-green-100 text-green-800'
      case 'Unknown': return 'bg-gray-100 text-gray-800'
      default: return 'bg-gray-100 text-gray-800'
    }
  }

  const getStatusIcon = (status: Instrument['status']) => {
    switch (status) {
      case 'Online': return <CheckCircle2 className="w-4 h-4" />
      case 'Unknown': return <Clock className="w-4 h-4" />
      default: return <Clock className="w-4 h-4" />
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      {/* Header */}
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-purple-500 to-indigo-600 rounded-xl flex items-center justify-center">
            <Settings className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Instrument Management</h1>
            <p className="text-gray-600 mt-1">Registered laboratory instruments (read-only)</p>
          </div>
        </div>
      </div>

      {/* Statistics */}
      <div className="grid grid-cols-3 gap-4 mb-6">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total Instruments</p>
              <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
            </div>
            <Activity className="w-8 h-8 text-gray-400" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Online (VISA address)</p>
              <p className="text-2xl font-bold text-green-600">{stats.online}</p>
            </div>
            <CheckCircle2 className="w-8 h-8 text-green-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Status Unknown</p>
              <p className="text-2xl font-bold text-gray-600">{stats.unknown}</p>
            </div>
            <Clock className="w-8 h-8 text-gray-400" />
          </div>
        </Card>
      </div>

      {/* Filters */}
      <div className="bg-white rounded-lg border border-gray-200 p-4 mb-6">
        <div className="grid grid-cols-3 gap-4">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <Input
              placeholder="Search instruments..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-10"
            />
          </div>
          <Select value={filterType} onValueChange={setFilterType}>
            <SelectTrigger>
              <SelectValue placeholder="Filter by type" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Types</SelectItem>
              {instrumentTypes.map(type => (
                <SelectItem key={type} value={type}>{type}</SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={filterStatus} onValueChange={setFilterStatus}>
            <SelectTrigger>
              <SelectValue placeholder="Filter by status" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Statuses</SelectItem>
              <SelectItem value="Online">Online</SelectItem>
              <SelectItem value="Unknown">Unknown</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>

      {/* Loading state */}
      {isLoading && (
        <div className="text-center py-12 text-gray-500">
          <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin" />
          <p className="text-sm">Loading instruments…</p>
        </div>
      )}

      {/* Error state */}
      {isError && !isLoading && (
        <div className="text-center py-12">
          <AlertCircle className="w-16 h-16 text-red-400 mx-auto mb-4 opacity-60" />
          <h3 className="text-lg font-medium text-red-600 mb-2">Could not load instruments</h3>
          <p className="text-gray-600">{getErrorMessage(error)}</p>
        </div>
      )}

      {/* Instruments Grid */}
      {!isLoading && !isError && (
        <div className="grid grid-cols-1 gap-4">
          {filteredInstruments.map((instrument) => (
            <Card key={instrument.id} className="p-6 hover:shadow-lg transition-shadow">
              <div className="flex items-start justify-between">
                <div className="flex-1">
                  <div className="flex items-center gap-3 mb-3">
                    <h3 className="text-lg font-semibold text-gray-900">{instrument.name}</h3>
                    <Badge className={getStatusColor(instrument.status)}>
                      {getStatusIcon(instrument.status)}
                      <span className="ml-1">{instrument.status}</span>
                    </Badge>
                    <Badge variant="outline">{instrument.type}</Badge>
                  </div>

                  <div className="grid grid-cols-4 gap-4 text-sm">
                    <div>
                      <p className="text-gray-600">ID</p>
                      <p className="font-medium text-gray-900 font-mono">{instrument.id}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Kind</p>
                      <p className="font-medium text-gray-900">{instrument.type}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Manufacturer</p>
                      <p className="font-medium text-gray-900">{instrument.manufacturer}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Model</p>
                      <p className="font-medium text-gray-900">{instrument.model}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Location</p>
                      <p className="font-medium text-gray-900">{instrument.location}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Next Calibration</p>
                      <p className="font-medium text-gray-900">{instrument.nextCalibration}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Next Maintenance</p>
                      <p className="font-medium text-gray-900">{instrument.nextMaintenance}</p>
                    </div>
                    <div>
                      <p className="text-gray-600">Technician</p>
                      <p className="font-medium text-gray-900">{instrument.technician}</p>
                    </div>
                  </div>
                </div>

                <div className="flex gap-2 ml-4">
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      setSelectedInstrument(instrument)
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

      {/* Empty state — the instruments endpoint returns an empty list. */}
      {!isLoading && !isError && filteredInstruments.length === 0 && (
        <div className="text-center py-12">
          <Settings className="w-16 h-16 text-gray-300 mx-auto mb-4" />
          <h3 className="text-lg font-medium text-gray-900 mb-2">
            {instruments.length === 0 ? 'No instruments configured' : 'No instruments found'}
          </h3>
          <p className="text-gray-600">
            {instruments.length === 0
              ? 'The instrument registry is empty.'
              : 'Try adjusting your search or filters'}
          </p>
        </div>
      )}

      {/* Details Dialog (view only) */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Instrument Details</DialogTitle>
          </DialogHeader>

          {selectedInstrument && (
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                <h2 className="text-2xl font-bold text-gray-900">{selectedInstrument.name}</h2>
                <Badge className={getStatusColor(selectedInstrument.status)}>
                  {getStatusIcon(selectedInstrument.status)}
                  <span className="ml-1">{selectedInstrument.status}</span>
                </Badge>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-3">
                  <div>
                    <Label className="text-gray-600">Instrument ID</Label>
                    <p className="font-medium font-mono">{selectedInstrument.id}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Kind / Type</Label>
                    <p className="font-medium">{selectedInstrument.type}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Manufacturer</Label>
                    <p className="font-medium">{selectedInstrument.manufacturer}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Model</Label>
                    <p className="font-medium">{selectedInstrument.model}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Serial Number</Label>
                    <p className="font-medium">{selectedInstrument.serialNumber}</p>
                  </div>
                </div>

                <div className="space-y-3">
                  <div>
                    <Label className="text-gray-600">Location</Label>
                    <p className="font-medium">{selectedInstrument.location}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Usage Hours</Label>
                    <p className="font-medium">{selectedInstrument.usageHours.toLocaleString()} hours</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Technician</Label>
                    <p className="font-medium">{selectedInstrument.technician}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Last Calibration</Label>
                    <p className="font-medium">{selectedInstrument.lastCalibration}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Next Calibration</Label>
                    <p className="font-medium">{selectedInstrument.nextCalibration}</p>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <Label className="text-gray-600">Last Maintenance</Label>
                  <p className="font-medium">{selectedInstrument.lastMaintenance}</p>
                </div>
                <div>
                  <Label className="text-gray-600">Next Maintenance</Label>
                  <p className="font-medium">{selectedInstrument.nextMaintenance}</p>
                </div>
              </div>

              <p className="text-xs text-gray-500 pt-2 border-t border-gray-100">
                Only ID, kind and connection status are tracked by the instrument
                registry. Fields shown as “—” are not exposed by the backend.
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
