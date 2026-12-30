'use client'
import { useState, useMemo } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { FileText, Plus, Search, GitBranch, CheckCircle, Clock, User, Calendar, Download, Loader2, AlertCircle } from 'lucide-react'
import { limsAPI, getErrorMessage, type Sop } from '@/lib/api-client'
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

interface SOP {
  id: string
  title: string
  category: string
  version: string
  status: 'draft' | 'in_review' | 'active' | 'archived'
  author: string
  effectiveDate: string
  reviewDate: string
  approver?: string
  description: string
  tags: string[]
}

interface NewSOPForm {
  title: string
  category: string
  description: string
  tags: string
}

// Map a real Sop (GET /api/v1/lims/sops/) onto the card view model. The backend
// SOP model has no status workflow / category / author / approver / effective &
// review dates / tags, so those are shown honestly as neutral defaults or "—"
// rather than fabricated. The real fields surfaced are number, title, version
// and hazard_level.
function toSOP(s: Sop): SOP {
  return {
    id: s.id,
    title: s.title,
    // Backend tracks no workflow status; a stored SOP is treated as active.
    status: 'active',
    // No category field exists; surface the real hazard_level instead.
    category: s.hazard_level || '—',
    // Real version is e.g. "2.1" (no "v" prefix) — render as returned.
    version: s.version,
    author: '—', // not tracked by the backend SOP model
    effectiveDate: '', // not tracked; hidden when empty
    reviewDate: s.created_at ? s.created_at.slice(0, 10) : '—',
    // approver intentionally omitted (not tracked)
    description: s.number, // backend has no description; surface the SOP number
    tags: [], // not tracked by the backend SOP model
  }
}

const statusConfig = {
  draft: { color: 'bg-gray-100 text-gray-800', icon: FileText, label: 'Draft' },
  in_review: { color: 'bg-yellow-100 text-yellow-800', icon: Clock, label: 'In Review' },
  active: { color: 'bg-green-100 text-green-800', icon: CheckCircle, label: 'Active' },
  archived: { color: 'bg-red-100 text-red-800', icon: FileText, label: 'Archived' }
}

const categoryColors: { [key: string]: string } = {
  'Safety': 'bg-red-100 text-red-800',
  'Sample Preparation': 'bg-blue-100 text-blue-800',
  'Equipment': 'bg-purple-100 text-purple-800',
  'Process': 'bg-green-100 text-green-800',
  'Data Management': 'bg-orange-100 text-orange-800'
}

export default function SOPsPage() {
  const queryClient = useQueryClient()
  const [searchTerm, setSearchTerm] = useState('')
  const [statusFilter, setStatusFilter] = useState<string>('all')
  const [showNewSOP, setShowNewSOP] = useState(false)
  const [selectedSOP, setSelectedSOP] = useState<SOP | null>(null)
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)

  const [newSOP, setNewSOP] = useState<NewSOPForm>({
    title: '',
    category: '',
    description: '',
    tags: ''
  })

  // Real SOPs from the LIMS service.
  const {
    data: rawSops,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['lims', 'sops'],
    queryFn: () => limsAPI.sops.list(),
  })
  const sops: SOP[] = useMemo(
    () => (rawSops ?? []).map(toSOP),
    [rawSops],
  )

  const createMutation = useMutation({
    // Backend SOPCreate requires number / title / version / body_md_uri and
    // accepts hazard_level. The form's category maps to hazard_level and the
    // description has no backend home, so it is folded into body_md_uri as a
    // placeholder URI. tags are UI-only and not persisted.
    mutationFn: (input: NewSOPForm) =>
      limsAPI.sops.create({
        number: `SOP-${Date.now()}`,
        title: input.title,
        version: '1.0',
        body_md_uri: `pending://${encodeURIComponent(input.description || input.title)}`,
        hazard_level: input.category || 'low',
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['lims', 'sops'] })
      setShowNewSOP(false)
      setNewSOP({ title: '', category: '', description: '', tags: '' })
    },
  })

  const filteredSOPs = sops.filter(sop => {
    const matchesSearch =
      sop.title.toLowerCase().includes(searchTerm.toLowerCase()) ||
      sop.category.toLowerCase().includes(searchTerm.toLowerCase()) ||
      sop.tags.some(tag => tag.toLowerCase().includes(searchTerm.toLowerCase()))

    const matchesStatus = statusFilter === 'all' || sop.status === statusFilter

    return matchesSearch && matchesStatus
  })

  const handleCreateSOP = () => createMutation.mutate(newSOP)

  const handleViewDetails = (sop: SOP) => {
    setSelectedSOP(sop)
    setShowDetailsDialog(true)
  }

  const stats = {
    total: sops.length,
    active: sops.filter(s => s.status === 'active').length,
    in_review: sops.filter(s => s.status === 'in_review').length,
    draft: sops.filter(s => s.status === 'draft').length
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-emerald-500 to-teal-500 rounded-xl flex items-center justify-center">
            <FileText className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">SOP Management</h1>
            <p className="text-gray-600 mt-1">Standard Operating Procedures with version control</p>
          </div>
        </div>
        <Button
          onClick={() => setShowNewSOP(true)}
          className="flex items-center gap-2"
        >
          <Plus className="w-5 h-5" />
          New SOP
        </Button>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total SOPs</p>
              <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
            </div>
            <FileText className="w-8 h-8 text-emerald-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Active</p>
              <p className="text-2xl font-bold text-green-600">{stats.active}</p>
            </div>
            <CheckCircle className="w-8 h-8 text-green-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">In Review</p>
              <p className="text-2xl font-bold text-yellow-600">{stats.in_review}</p>
            </div>
            <Clock className="w-8 h-8 text-yellow-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Draft</p>
              <p className="text-2xl font-bold text-gray-600">{stats.draft}</p>
            </div>
            <FileText className="w-8 h-8 text-gray-500" />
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
              placeholder="Search by title, category, or tags..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="pl-10"
            />
          </div>
          <div className="flex gap-2">
            <Select value={statusFilter} onValueChange={setStatusFilter}>
              <SelectTrigger className="w-[180px]">
                <SelectValue placeholder="All Status" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All Status</SelectItem>
                <SelectItem value="draft">Draft</SelectItem>
                <SelectItem value="in_review">In Review</SelectItem>
                <SelectItem value="active">Active</SelectItem>
                <SelectItem value="archived">Archived</SelectItem>
              </SelectContent>
            </Select>
            <Button variant="outline" className="flex items-center gap-2">
              <Download className="w-4 h-4" />
              Export
            </Button>
          </div>
        </div>
      </Card>

      {/* SOPs List */}
      <div className="space-y-4">
        {filteredSOPs.map((sop) => {
          const StatusIcon = statusConfig[sop.status].icon
          return (
            <Card key={sop.id} className="p-6 hover:shadow-md transition-shadow">
              <div className="flex items-start justify-between mb-3">
                <div className="flex-1">
                  <div className="flex items-center gap-2 mb-2 flex-wrap">
                    <h3 className="text-lg font-semibold text-gray-900">{sop.title}</h3>
                    <Badge className={categoryColors[sop.category] || 'bg-gray-100 text-gray-800'}>
                      {sop.category}
                    </Badge>
                    <Badge className={statusConfig[sop.status].color}>
                      <StatusIcon className="w-3 h-3 mr-1" />
                      {statusConfig[sop.status].label}
                    </Badge>
                  </div>
                  <p className="text-sm text-gray-600 mb-3">{sop.description}</p>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-3">
                <div className="flex items-center gap-2 text-sm">
                  <GitBranch className="w-4 h-4 text-gray-400" />
                  <span className="font-mono font-medium text-gray-900">{sop.version}</span>
                </div>
                <div className="flex items-center gap-2 text-sm text-gray-600">
                  <User className="w-4 h-4 text-gray-400" />
                  {sop.author}
                </div>
                {sop.effectiveDate && (
                  <div className="flex items-center gap-2 text-sm text-gray-600">
                    <Calendar className="w-4 h-4 text-gray-400" />
                    Effective: {sop.effectiveDate}
                  </div>
                )}
                <div className="flex items-center gap-2 text-sm text-gray-600">
                  <Calendar className="w-4 h-4 text-gray-400" />
                  Review: {sop.reviewDate}
                </div>
              </div>

              {sop.approver && (
                <div className="bg-green-50 border border-green-200 rounded-lg p-2 mb-3">
                  <p className="text-sm text-green-800">
                    <CheckCircle className="w-4 h-4 inline mr-1" />
                    Approved by {sop.approver}
                  </p>
                </div>
              )}

              <div className="flex flex-wrap gap-2 mb-3">
                {sop.tags.map(tag => (
                  <span key={tag} className="px-2 py-1 bg-gray-100 text-gray-700 text-xs rounded-full">
                    #{tag}
                  </span>
                ))}
              </div>

              <div className="flex gap-2 pt-3 border-t border-gray-200">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => handleViewDetails(sop)}
                  className="text-emerald-600 hover:text-emerald-900"
                >
                  View SOP
                </Button>
              </div>
            </Card>
          )
        })}

        {isLoading && (
          <Card className="p-12 text-center">
            <Loader2 className="w-8 h-8 text-gray-400 mx-auto mb-4 animate-spin" />
            <p className="text-gray-500">Loading SOPs…</p>
          </Card>
        )}

        {isError && !isLoading && (
          <Card className="p-12 text-center">
            <AlertCircle className="w-12 h-12 text-red-400 mx-auto mb-4 opacity-60" />
            <p className="text-lg font-medium text-red-600 mb-2">Could not load SOPs</p>
            <p className="text-sm text-gray-500">{getErrorMessage(error)}</p>
          </Card>
        )}

        {!isLoading && !isError && filteredSOPs.length === 0 && (
          <Card className="p-12 text-center">
            <FileText className="w-12 h-12 text-gray-400 mx-auto mb-4" />
            <p className="text-gray-500">No SOPs found matching your criteria</p>
          </Card>
        )}
      </div>

      {/* New SOP Dialog */}
      <Dialog open={showNewSOP} onOpenChange={setShowNewSOP}>
        <DialogContent className="max-w-2xl">
          <DialogHeader>
            <DialogTitle>Create New SOP</DialogTitle>
            <DialogDescription>
              Create a new Standard Operating Procedure
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4">
            <div>
              <label htmlFor="sops-title" className="text-sm font-medium text-gray-700 mb-1 block">
                Title *
              </label>
              <Input id="sops-title"
                value={newSOP.title}
                onChange={(e) => setNewSOP({ ...newSOP, title: e.target.value })}
                placeholder="e.g., Chemical Storage Procedure"
              />
            </div>

            <div>
              <label htmlFor="sops-hazard" className="text-sm font-medium text-gray-700 mb-1 block">
                Hazard Level *
              </label>
              <Select
                value={newSOP.category}
                onValueChange={(value) => setNewSOP({ ...newSOP, category: value })}
              >
                <SelectTrigger id="sops-hazard">
                  <SelectValue placeholder="Select hazard level" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="low">Low</SelectItem>
                  <SelectItem value="medium">Medium</SelectItem>
                  <SelectItem value="high">High</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div>
              <label htmlFor="sops-description" className="text-sm font-medium text-gray-700 mb-1 block">
                Description *
              </label>
              <Textarea id="sops-description"
                value={newSOP.description}
                onChange={(e) => setNewSOP({ ...newSOP, description: e.target.value })}
                placeholder="Describe the purpose and scope of this SOP..."
                className="min-h-[120px]"
              />
            </div>

            <div>
              <label htmlFor="sops-tags" className="text-sm font-medium text-gray-700 mb-1 block">
                Tags
              </label>
              <Input id="sops-tags"
                value={newSOP.tags}
                onChange={(e) => setNewSOP({ ...newSOP, tags: e.target.value })}
                placeholder="e.g., safety, chemicals, storage (comma-separated)"
              />
            </div>
          </div>

          {createMutation.isError && (
            <p className="text-sm text-red-600">{getErrorMessage(createMutation.error)}</p>
          )}
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setShowNewSOP(false)}
            >
              Cancel
            </Button>
            <Button
              onClick={handleCreateSOP}
              disabled={!newSOP.title || !newSOP.category || createMutation.isPending}
            >
              {createMutation.isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Create SOP
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Details Dialog */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>SOP Details</DialogTitle>
            <DialogDescription>
              {selectedSOP?.id}
            </DialogDescription>
          </DialogHeader>

          {selectedSOP && (
            <div className="space-y-4">
              <div>
                <h3 className="text-xl font-bold text-gray-900 mb-2">{selectedSOP.title}</h3>
                <div className="flex flex-wrap gap-2 mb-4">
                  <Badge className={categoryColors[selectedSOP.category]}>
                    {selectedSOP.category}
                  </Badge>
                  <Badge className={statusConfig[selectedSOP.status].color}>
                    {statusConfig[selectedSOP.status].label}
                  </Badge>
                  <Badge variant="outline">{selectedSOP.version}</Badge>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">SOP Number</p>
                <p className="text-sm text-gray-900">{selectedSOP.description}</p>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <p className="text-sm font-medium text-gray-500">Author</p>
                    <p className="text-base text-gray-900">{selectedSOP.author}</p>
                  </div>
                  {selectedSOP.approver && (
                    <div>
                      <p className="text-sm font-medium text-gray-500">Approver</p>
                      <p className="text-base text-gray-900">{selectedSOP.approver}</p>
                    </div>
                  )}
                  {selectedSOP.effectiveDate && (
                    <div>
                      <p className="text-sm font-medium text-gray-500">Effective Date</p>
                      <p className="text-base text-gray-900">{selectedSOP.effectiveDate}</p>
                    </div>
                  )}
                  <div>
                    <p className="text-sm font-medium text-gray-500">Review Date</p>
                    <p className="text-base text-gray-900">{selectedSOP.reviewDate}</p>
                  </div>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <p className="text-sm font-medium text-gray-500 mb-2">Tags</p>
                <div className="flex flex-wrap gap-2">
                  {selectedSOP.tags.map(tag => (
                    <span key={tag} className="px-2 py-1 bg-gray-100 text-gray-700 text-xs rounded-full">
                      #{tag}
                    </span>
                  ))}
                </div>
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
