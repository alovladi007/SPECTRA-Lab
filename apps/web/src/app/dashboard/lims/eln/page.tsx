'use client'
import { useState, useMemo } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { BookOpen, Plus, Search, Calendar, User, FileText, Tag, Lock, Edit3, Eye, Loader2, AlertCircle } from 'lucide-react'
import { limsAPI, getErrorMessage, type ElnEntry } from '@/lib/api-client'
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

interface LabEntry {
  id: string
  title: string
  author: string
  date: string
  tags: string[]
  type: 'experiment' | 'protocol' | 'observation' | 'analysis'
  status: 'draft' | 'under_review' | 'approved' | 'locked'
  attachments: number
  excerpt: string
  content?: string
}

interface NewEntryForm {
  title: string
  type: 'experiment' | 'protocol' | 'observation' | 'analysis'
  tags: string
  content: string
}

// Map a real ElnEntry (GET /api/v1/lims/eln/) onto the card view model. The
// backend ELN model has no entry type / author name / tags / attachments, so
// those are shown honestly as neutral defaults or "—" rather than fabricated.
// The signing state is real: a signed entry is treated as "locked".
function toLabEntry(e: ElnEntry): LabEntry {
  const body = e.body_markdown || ''
  return {
    id: e.id,
    title: e.title,
    author: '—', // only an author_id UUID exists; no display name is tracked
    date: e.created_at ? e.created_at.slice(0, 10) : '—',
    tags: [], // not tracked by the backend ELN model
    type: 'experiment', // backend has no entry-type field; neutral default
    // The backend tracks signing, not a multi-step review workflow.
    status: e.signed ? 'locked' : 'draft',
    attachments: 0, // not tracked by the backend ELN model
    excerpt: body.length > 140 ? `${body.slice(0, 140)}…` : body,
    content: body,
  }
}

const typeColors = {
  experiment: 'bg-blue-100 text-blue-800',
  protocol: 'bg-purple-100 text-purple-800',
  observation: 'bg-green-100 text-green-800',
  analysis: 'bg-orange-100 text-orange-800'
}

const statusConfig = {
  draft: { icon: Edit3, color: 'bg-gray-100 text-gray-800', label: 'Draft' },
  under_review: { icon: Eye, color: 'bg-yellow-100 text-yellow-800', label: 'Under Review' },
  approved: { icon: FileText, color: 'bg-green-100 text-green-800', label: 'Approved' },
  locked: { icon: Lock, color: 'bg-red-100 text-red-800', label: 'Locked' }
}

export default function ELNPage() {
  const queryClient = useQueryClient()
  const [searchTerm, setSearchTerm] = useState('')
  const [typeFilter, setTypeFilter] = useState<string>('all')
  const [showNewEntry, setShowNewEntry] = useState(false)
  const [selectedEntry, setSelectedEntry] = useState<LabEntry | null>(null)
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)

  const [newEntry, setNewEntry] = useState<NewEntryForm>({
    title: '',
    type: 'experiment',
    tags: '',
    content: ''
  })

  // Real ELN entries from the LIMS service.
  const {
    data: rawEntries,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['lims', 'eln'],
    queryFn: () => limsAPI.eln.list(),
  })
  const entries: LabEntry[] = useMemo(
    () => (rawEntries ?? []).map(toLabEntry),
    [rawEntries],
  )

  const createMutation = useMutation({
    // Backend ELNCreate accepts title / body_markdown / linked_entities. The
    // form's type/tags are UI-only and not persisted by the backend.
    mutationFn: (input: NewEntryForm) =>
      limsAPI.eln.create({
        title: input.title,
        body_markdown: input.content,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['lims', 'eln'] })
      setShowNewEntry(false)
      setNewEntry({ title: '', type: 'experiment', tags: '', content: '' })
    },
  })

  // Apply a real 21 CFR Part 11 e-signature (POST /api/v1/lims/eln/{id}/sign),
  // which locks the entry.
  const signMutation = useMutation({
    mutationFn: (entryId: string) => limsAPI.eln.sign(entryId, {}),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['lims', 'eln'] })
    },
  })

  const filteredEntries = entries.filter(entry => {
    const matchesSearch =
      entry.title.toLowerCase().includes(searchTerm.toLowerCase()) ||
      entry.author.toLowerCase().includes(searchTerm.toLowerCase()) ||
      entry.tags.some(tag => tag.toLowerCase().includes(searchTerm.toLowerCase()))

    const matchesType = typeFilter === 'all' || entry.type === typeFilter

    return matchesSearch && matchesType
  })

  const handleCreateEntry = () => createMutation.mutate(newEntry)

  const handleViewDetails = (entry: LabEntry) => {
    setSelectedEntry(entry)
    setShowDetailsDialog(true)
  }

  const stats = {
    total: entries.length,
    experiments: entries.filter(e => e.type === 'experiment').length,
    protocols: entries.filter(e => e.type === 'protocol').length,
    under_review: entries.filter(e => e.status === 'under_review').length
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-indigo-500 to-blue-500 rounded-xl flex items-center justify-center">
            <BookOpen className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Electronic Lab Notebook</h1>
            <p className="text-gray-600 mt-1">Document experiments, protocols, and observations</p>
          </div>
        </div>
        <Button
          onClick={() => setShowNewEntry(true)}
          className="flex items-center gap-2"
        >
          <Plus className="w-5 h-5" />
          New Entry
        </Button>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total Entries</p>
              <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
            </div>
            <BookOpen className="w-8 h-8 text-indigo-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Experiments</p>
              <p className="text-2xl font-bold text-blue-600">{stats.experiments}</p>
            </div>
            <FileText className="w-8 h-8 text-blue-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Protocols</p>
              <p className="text-2xl font-bold text-purple-600">{stats.protocols}</p>
            </div>
            <FileText className="w-8 h-8 text-purple-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Under Review</p>
              <p className="text-2xl font-bold text-orange-600">{stats.under_review}</p>
            </div>
            <Eye className="w-8 h-8 text-orange-500" />
          </div>
        </Card>
      </div>

      {/* Filters */}
      <Card className="p-4">
        <div className="flex flex-col md:flex-row gap-4">
          <div className="flex-1 relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <Input
              type="text"
              placeholder="Search by title, author, or tags..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="pl-10"
            />
          </div>
          <Select value={typeFilter} onValueChange={setTypeFilter}>
            <SelectTrigger className="w-full md:w-[200px]">
              <SelectValue placeholder="All Types" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Types</SelectItem>
              <SelectItem value="experiment">Experiments</SelectItem>
              <SelectItem value="protocol">Protocols</SelectItem>
              <SelectItem value="observation">Observations</SelectItem>
              <SelectItem value="analysis">Analysis</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </Card>

      {/* Entries List */}
      <div className="space-y-4">
        {filteredEntries.map((entry) => {
          const StatusIcon = statusConfig[entry.status].icon
          return (
            <Card key={entry.id} className="p-6 hover:shadow-md transition-shadow">
              <div className="flex items-start justify-between mb-3">
                <div className="flex-1">
                  <div className="flex items-center gap-2 mb-2 flex-wrap">
                    <h3 className="text-lg font-semibold text-gray-900">{entry.title}</h3>
                    <Badge className={typeColors[entry.type]}>
                      {entry.type}
                    </Badge>
                    <Badge className={statusConfig[entry.status].color}>
                      <StatusIcon className="w-3 h-3 mr-1" />
                      {statusConfig[entry.status].label}
                    </Badge>
                  </div>
                  <p className="text-sm text-gray-600 mb-3">{entry.excerpt}</p>
                  <div className="flex flex-wrap items-center gap-4 text-sm text-gray-500">
                    <div className="flex items-center gap-1">
                      <User className="w-4 h-4" />
                      {entry.author}
                    </div>
                    <div className="flex items-center gap-1">
                      <Calendar className="w-4 h-4" />
                      {entry.date}
                    </div>
                    <div className="flex items-center gap-1">
                      <FileText className="w-4 h-4" />
                      {entry.attachments} attachments
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2 mt-3">
                    {entry.tags.map(tag => (
                      <span key={tag} className="flex items-center gap-1 px-2 py-1 bg-gray-100 text-gray-700 text-xs rounded-full">
                        <Tag className="w-3 h-3" />
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
              <div className="flex gap-2 pt-3 border-t border-gray-200">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => handleViewDetails(entry)}
                  className="text-indigo-600 hover:text-indigo-900"
                >
                  View Entry
                </Button>
                {entry.status !== 'locked' && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => signMutation.mutate(entry.id)}
                    disabled={signMutation.isPending && signMutation.variables === entry.id}
                    className="text-green-600 hover:text-green-900"
                  >
                    {signMutation.isPending && signMutation.variables === entry.id ? (
                      <Loader2 className="w-4 h-4 mr-1 animate-spin" />
                    ) : (
                      <Lock className="w-4 h-4 mr-1" />
                    )}
                    Sign & Lock
                  </Button>
                )}
              </div>
            </Card>
          )
        })}

        {isLoading && (
          <Card className="p-12 text-center">
            <Loader2 className="w-8 h-8 text-gray-400 mx-auto mb-4 animate-spin" />
            <p className="text-gray-500">Loading entries…</p>
          </Card>
        )}

        {isError && !isLoading && (
          <Card className="p-12 text-center">
            <AlertCircle className="w-12 h-12 text-red-400 mx-auto mb-4 opacity-60" />
            <p className="text-lg font-medium text-red-600 mb-2">Could not load entries</p>
            <p className="text-sm text-gray-500">{getErrorMessage(error)}</p>
          </Card>
        )}

        {!isLoading && !isError && filteredEntries.length === 0 && (
          <Card className="p-12 text-center">
            <BookOpen className="w-12 h-12 text-gray-400 mx-auto mb-4" />
            <p className="text-gray-500">No entries found matching your criteria</p>
          </Card>
        )}
      </div>

      {signMutation.isError && (
        <p className="text-sm text-red-600">{getErrorMessage(signMutation.error)}</p>
      )}

      {/* New Entry Dialog */}
      <Dialog open={showNewEntry} onOpenChange={setShowNewEntry}>
        <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>New Lab Notebook Entry</DialogTitle>
            <DialogDescription>
              Create a new entry to document your work
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4">
            <div>
              <label htmlFor="eln-title" className="text-sm font-medium text-gray-700 mb-1 block">
                Title *
              </label>
              <Input id="eln-title"
                value={newEntry.title}
                onChange={(e) => setNewEntry({ ...newEntry, title: e.target.value })}
                placeholder="e.g., Silicon Wafer Characterization"
              />
            </div>

            <div>
              <label htmlFor="eln-type" className="text-sm font-medium text-gray-700 mb-1 block">
                Entry Type *
              </label>
              <Select
                value={newEntry.type}
                onValueChange={(value: any) => setNewEntry({ ...newEntry, type: value })}
              >
                <SelectTrigger id="eln-type">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="experiment">Experiment</SelectItem>
                  <SelectItem value="protocol">Protocol</SelectItem>
                  <SelectItem value="observation">Observation</SelectItem>
                  <SelectItem value="analysis">Analysis</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div>
              <label htmlFor="eln-tags" className="text-sm font-medium text-gray-700 mb-1 block">
                Tags
              </label>
              <Input id="eln-tags"
                value={newEntry.tags}
                onChange={(e) => setNewEntry({ ...newEntry, tags: e.target.value })}
                placeholder="e.g., characterization, electrical, wafer (comma-separated)"
              />
            </div>

            <div>
              <label htmlFor="eln-content" className="text-sm font-medium text-gray-700 mb-1 block">
                Content *
              </label>
              <Textarea id="eln-content"
                value={newEntry.content}
                onChange={(e) => setNewEntry({ ...newEntry, content: e.target.value })}
                placeholder="Document your experiment, protocol, or observations in detail..."
                className="min-h-[200px]"
              />
            </div>
          </div>

          {createMutation.isError && (
            <p className="text-sm text-red-600">{getErrorMessage(createMutation.error)}</p>
          )}
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setShowNewEntry(false)}
            >
              Cancel
            </Button>
            <Button
              onClick={handleCreateEntry}
              disabled={!newEntry.title || !newEntry.content || createMutation.isPending}
            >
              {createMutation.isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Create Entry
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Details Dialog */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Lab Notebook Entry</DialogTitle>
            <DialogDescription>
              Entry ID: {selectedEntry?.id}
            </DialogDescription>
          </DialogHeader>

          {selectedEntry && (
            <div className="space-y-4">
              <div>
                <h3 className="text-xl font-bold text-gray-900 mb-2">{selectedEntry.title}</h3>
                <div className="flex flex-wrap gap-2 mb-4">
                  <Badge className={typeColors[selectedEntry.type]}>
                    {selectedEntry.type}
                  </Badge>
                  <Badge className={statusConfig[selectedEntry.status].color}>
                    {statusConfig[selectedEntry.status].label}
                  </Badge>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <div className="grid grid-cols-2 gap-4 mb-4">
                  <div>
                    <p className="text-sm font-medium text-gray-500">Author</p>
                    <p className="text-base text-gray-900">{selectedEntry.author}</p>
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-500">Date</p>
                    <p className="text-base text-gray-900">{selectedEntry.date}</p>
                  </div>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Tags</p>
                <div className="flex flex-wrap gap-2">
                  {selectedEntry.tags.map(tag => (
                    <span key={tag} className="flex items-center gap-1 px-2 py-1 bg-gray-100 text-gray-700 text-xs rounded-full">
                      <Tag className="w-3 h-3" />
                      {tag}
                    </span>
                  ))}
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Content</p>
                <div className="bg-gray-50 rounded-lg p-4">
                  <p className="text-sm text-gray-900 whitespace-pre-wrap">{selectedEntry.content}</p>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Attachments</p>
                <p className="text-sm text-gray-600">{selectedEntry.attachments} file(s) attached</p>
              </div>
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
