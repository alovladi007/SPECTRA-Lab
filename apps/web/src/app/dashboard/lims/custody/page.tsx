'use client'
import { useState, useMemo } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Shield, Search, Plus, ArrowRight, User, Calendar, MapPin, AlertCircle, Loader2 } from 'lucide-react'
import { limsAPI, getErrorMessage, type LimsCustodyEvent, type LimsSample } from '@/lib/api-client'
import { Card } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter
} from '@/components/ui/dialog'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'

// View model the timeline/table renders. Backed by the real custody event shape
// (services/lims/app/api/custody.py). Fields the mock invented (status workflow,
// condition, temperature, signatures) are not tracked by the backend and are
// shown honestly as "—" rather than fabricated.
interface CustodyRecord {
  id: string
  sample: string
  from: string
  to: string
  location: string
  note: string
  timestamp: string
}

// Map a real LimsCustodyEvent onto the timeline view model. All nullable backend
// fields are guarded.
function toRecord(e: LimsCustodyEvent): CustodyRecord {
  return {
    id: e.id,
    sample: e.sample_name ?? e.sample_id,
    from: e.from_user ?? '—',
    to: e.to_user,
    location: e.location ?? '—',
    note: e.note ?? '',
    timestamp: e.created_at,
  }
}

interface NewTransferForm {
  sample_id: string
  to_user: string
  from_user: string
  location: string
  note: string
}

const EMPTY_FORM: NewTransferForm = {
  sample_id: '',
  to_user: '',
  from_user: '',
  location: '',
  note: '',
}

export default function CustodyPage() {
  const queryClient = useQueryClient()
  const [searchTerm, setSearchTerm] = useState('')
  const [showNewTransfer, setShowNewTransfer] = useState(false)
  const [selectedRecord, setSelectedRecord] = useState<CustodyRecord | null>(null)
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)
  const [newTransfer, setNewTransfer] = useState<NewTransferForm>(EMPTY_FORM)

  // Real chain-of-custody events from the LIMS service.
  const {
    data: rawEvents,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['lims', 'custody'],
    queryFn: () => limsAPI.custody.list(),
  })
  const records: CustodyRecord[] = useMemo(
    () => (rawEvents ?? []).map(toRecord),
    [rawEvents],
  )

  // Samples for the create-form picker.
  const { data: rawSamples } = useQuery({
    queryKey: ['lims', 'samples'],
    queryFn: () => limsAPI.samples.list(),
  })
  const samples: LimsSample[] = rawSamples ?? []

  const createMutation = useMutation({
    mutationFn: (input: NewTransferForm) =>
      limsAPI.custody.create({
        sample_id: input.sample_id,
        to_user: input.to_user,
        from_user: input.from_user || undefined,
        location: input.location || undefined,
        note: input.note || undefined,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['lims', 'custody'] })
      setShowNewTransfer(false)
      setNewTransfer(EMPTY_FORM)
    },
  })

  const filteredRecords = useMemo(() => {
    const term = searchTerm.toLowerCase()
    return records.filter(record =>
      record.sample.toLowerCase().includes(term) ||
      record.id.toLowerCase().includes(term) ||
      record.from.toLowerCase().includes(term) ||
      record.to.toLowerCase().includes(term)
    )
  }, [records, searchTerm])

  const stats = useMemo(() => ({
    total: records.length,
    // Custodians on the receiving end of a transfer (distinct).
    custodians: new Set(records.map(r => r.to)).size,
    // Samples that have at least one custody event (distinct).
    samples: new Set(records.map(r => r.sample)).size,
  }), [records])

  const handleCreateTransfer = () => createMutation.mutate(newTransfer)

  const canSubmit = Boolean(newTransfer.sample_id && newTransfer.to_user)

  const formatTimestamp = (ts: string) => {
    if (!ts) return '—'
    const d = new Date(ts)
    return Number.isNaN(d.getTime()) ? ts : d.toLocaleString()
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-purple-500 to-pink-500 rounded-xl flex items-center justify-center">
            <Shield className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Chain of Custody</h1>
            <p className="text-gray-600 mt-1">Track sample transfers with audit trail</p>
          </div>
        </div>
        <Button
          onClick={() => setShowNewTransfer(true)}
          className="flex items-center gap-2"
        >
          <Plus className="w-5 h-5" />
          Record Transfer
        </Button>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total Transfers</p>
              <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
            </div>
            <Shield className="w-8 h-8 text-purple-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Custodians</p>
              <p className="text-2xl font-bold text-blue-600">{stats.custodians}</p>
            </div>
            <User className="w-8 h-8 text-blue-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Samples Tracked</p>
              <p className="text-2xl font-bold text-green-600">{stats.samples}</p>
            </div>
            <ArrowRight className="w-8 h-8 text-green-500" />
          </div>
        </Card>
      </div>

      {/* Filters */}
      <Card className="p-4">
        <div className="relative">
          <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
          <Input
            type="text"
            placeholder="Search by sample, person, or ID..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="pl-10"
          />
        </div>
      </Card>

      {/* Loading */}
      {isLoading && (
        <Card className="p-12 text-center">
          <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin text-purple-500" />
          <p className="text-gray-500">Loading custody events…</p>
        </Card>
      )}

      {/* Error */}
      {isError && !isLoading && (
        <Card className="p-12 text-center">
          <AlertCircle className="w-12 h-12 text-red-400 mx-auto mb-4 opacity-60" />
          <p className="text-lg font-medium text-red-600 mb-2">Could not load custody events</p>
          <p className="text-sm text-gray-500">{getErrorMessage(error)}</p>
        </Card>
      )}

      {/* Transfer Records */}
      {!isLoading && !isError && (
        <div className="space-y-4">
          {filteredRecords.map((record) => (
            <Card key={record.id} className="p-6">
              <div className="flex items-start justify-between mb-4">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 bg-purple-100 rounded-lg flex items-center justify-center">
                    <Shield className="w-5 h-5 text-purple-600" />
                  </div>
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900">{record.sample}</h3>
                    <p className="text-sm text-gray-500">Event: {record.id}</p>
                  </div>
                </div>
                <Badge className="bg-gray-100 text-gray-700">
                  <Calendar className="w-4 h-4 mr-1" />
                  {formatTimestamp(record.timestamp)}
                </Badge>
              </div>

              {/* Transfer Timeline */}
              <div className="flex items-center gap-4">
                {/* From */}
                <div className="flex-1 bg-gray-50 rounded-lg p-4">
                  <p className="text-xs text-gray-500 uppercase font-medium mb-2">From</p>
                  <div className="flex items-center gap-2 text-sm">
                    <User className="w-4 h-4 text-gray-400" />
                    <span className="font-medium text-gray-900">{record.from}</span>
                  </div>
                </div>

                {/* Arrow */}
                <div className="flex-shrink-0">
                  <ArrowRight className="w-8 h-8 text-purple-500" />
                </div>

                {/* To */}
                <div className="flex-1 bg-gray-50 rounded-lg p-4">
                  <p className="text-xs text-gray-500 uppercase font-medium mb-2">To</p>
                  <div className="flex items-center gap-2 text-sm">
                    <User className="w-4 h-4 text-gray-400" />
                    <span className="font-medium text-gray-900">{record.to}</span>
                  </div>
                </div>
              </div>

              {/* Location and Note */}
              <div className="mt-4 pt-4 border-t border-gray-200">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <p className="text-xs text-gray-500 uppercase font-medium mb-1">Location</p>
                    <div className="flex items-center gap-2 text-sm text-gray-900">
                      <MapPin className="w-4 h-4 text-gray-400" />
                      {record.location}
                    </div>
                  </div>
                  {record.note && (
                    <div>
                      <p className="text-xs text-gray-500 uppercase font-medium mb-1">Note</p>
                      <p className="text-sm text-gray-900">{record.note}</p>
                    </div>
                  )}
                </div>
              </div>

              {/* Actions */}
              <div className="mt-4 pt-4 border-t border-gray-200 flex gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => {
                    setSelectedRecord(record)
                    setShowDetailsDialog(true)
                  }}
                  className="text-purple-600 hover:text-purple-900"
                >
                  View Details
                </Button>
              </div>
            </Card>
          ))}

          {filteredRecords.length === 0 && (
            <Card className="p-12 text-center">
              <Shield className="w-12 h-12 text-gray-400 mx-auto mb-4" />
              <p className="text-gray-500">
                {searchTerm
                  ? 'No custody events match your search'
                  : 'No custody events yet — record a transfer below.'}
              </p>
            </Card>
          )}
        </div>
      )}

      {/* New Transfer Dialog */}
      <Dialog open={showNewTransfer} onOpenChange={setShowNewTransfer}>
        <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Record Custody Transfer</DialogTitle>
            <DialogDescription>
              Log a chain-of-custody transfer for a sample
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4">
            <div>
              <label htmlFor="custody-sample" className="text-sm font-medium text-gray-700 mb-1 block">
                Sample *
              </label>
              <Select
                value={newTransfer.sample_id}
                onValueChange={(value) => setNewTransfer({ ...newTransfer, sample_id: value })}
              >
                <SelectTrigger id="custody-sample">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {samples.map((s) => (
                    <SelectItem key={s.id} value={s.id}>
                      {s.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label htmlFor="custody-to" className="text-sm font-medium text-gray-700 mb-1 block">
                  To (custodian) *
                </label>
                <Input id="custody-to"
                  value={newTransfer.to_user}
                  onChange={(e) => setNewTransfer({ ...newTransfer, to_user: e.target.value })}
                  placeholder="e.g., Dr. Johnson"
                />
              </div>
              <div>
                <label htmlFor="custody-from" className="text-sm font-medium text-gray-700 mb-1 block">
                  From
                </label>
                <Input id="custody-from"
                  value={newTransfer.from_user}
                  onChange={(e) => setNewTransfer({ ...newTransfer, from_user: e.target.value })}
                  placeholder="e.g., Dr. Smith"
                />
              </div>
            </div>

            <div>
              <label htmlFor="custody-location" className="text-sm font-medium text-gray-700 mb-1 block">
                Location
              </label>
              <Input id="custody-location"
                value={newTransfer.location}
                onChange={(e) => setNewTransfer({ ...newTransfer, location: e.target.value })}
                placeholder="e.g., Testing-Lab1"
              />
            </div>

            <div>
              <label htmlFor="custody-note" className="text-sm font-medium text-gray-700 mb-1 block">
                Note
              </label>
              <Textarea id="custody-note"
                value={newTransfer.note}
                onChange={(e) => setNewTransfer({ ...newTransfer, note: e.target.value })}
                placeholder="Any additional details about this transfer"
                className="min-h-[80px]"
              />
            </div>
          </div>

          {createMutation.isError && (
            <p className="text-sm text-red-600">{getErrorMessage(createMutation.error)}</p>
          )}
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setShowNewTransfer(false)}
            >
              Cancel
            </Button>
            <Button
              onClick={handleCreateTransfer}
              disabled={!canSubmit || createMutation.isPending}
            >
              {createMutation.isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Record Transfer
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Details Dialog */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-2xl">
          <DialogHeader>
            <DialogTitle>Chain of Custody Details</DialogTitle>
            <DialogDescription>
              Complete transfer information and audit trail
            </DialogDescription>
          </DialogHeader>

          {selectedRecord && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <p className="text-sm font-medium text-gray-500">Event ID</p>
                  <p className="text-base font-semibold text-gray-900">{selectedRecord.id}</p>
                </div>
                <div>
                  <p className="text-sm font-medium text-gray-500">Timestamp</p>
                  <p className="text-base font-semibold text-gray-900">{formatTimestamp(selectedRecord.timestamp)}</p>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Sample</p>
                <div className="bg-gray-50 rounded-lg p-3">
                  <p className="text-sm">{selectedRecord.sample}</p>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Transfer From</p>
                <div className="bg-gray-50 rounded-lg p-3">
                  <p className="text-sm"><span className="font-medium">Person:</span> {selectedRecord.from}</p>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Transfer To</p>
                <div className="bg-gray-50 rounded-lg p-3">
                  <p className="text-sm"><span className="font-medium">Person:</span> {selectedRecord.to}</p>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Location</p>
                <div className="bg-gray-50 rounded-lg p-3">
                  <p className="text-sm">{selectedRecord.location}</p>
                </div>
              </div>

              {selectedRecord.note && (
                <div className="border-t border-gray-200 pt-4">
                  <p className="text-sm font-medium text-gray-500 mb-2">Note</p>
                  <div className="bg-gray-50 rounded-lg p-3">
                    <p className="text-sm">{selectedRecord.note}</p>
                  </div>
                </div>
              )}
            </div>
          )}

          <DialogFooter>
            <Button onClick={() => setShowDetailsDialog(false)}>
              Close
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
