'use client'
import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { PenTool, Search, CheckCircle, AlertCircle, User, Calendar, FileText, Loader2 } from 'lucide-react'
import { limsAPI, getErrorMessage, type LimsSignature } from '@/lib/api-client'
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

// View model the cards render. Backed by the real LIMS e-signature shape
// (GET /api/v1/lims/signatures) — these are completed, recorded signatures
// (21 CFR Part 11 ledger). Fields the legacy mock invented (reason, due date,
// signature type, IP, certificate details) are not tracked by the backend and
// are shown honestly as "—"/hidden rather than fabricated. Signatures are
// CREATED from the ELN page's sign action, never from this view.
interface SignatureVM {
  id: string
  entry: string
  signer: string
  method: string
  signedAt: string
  status: 'Signed'
  hasBlob: boolean
}

// Map a real LimsSignature onto the card view model.
function toSignatureVM(s: LimsSignature): SignatureVM {
  return {
    id: s.id,
    entry: s.entry_title ?? s.entry_id,
    signer: s.signer_name ?? s.signer_id,
    method: s.method,
    signedAt: s.signed_at,
    status: 'Signed',
    hasBlob: !!s.signature_blob_uri,
  }
}

export default function SignaturesPage() {
  const [searchTerm, setSearchTerm] = useState('')
  const [methodFilter, setMethodFilter] = useState<string>('all')
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)
  const [selectedSignature, setSelectedSignature] = useState<SignatureVM | null>(null)

  // Real e-signatures from the LIMS service (read-only ledger).
  const {
    data: rawSignatures,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['lims', 'signatures'],
    queryFn: () => limsAPI.signatures.list(),
  })
  const signatures: SignatureVM[] = useMemo(
    () => (rawSignatures ?? []).map(toSignatureVM),
    [rawSignatures],
  )

  // Methods present in the data, for the filter dropdown.
  const methodOptions = useMemo(
    () => Array.from(new Set(signatures.map((s) => s.method))).sort(),
    [signatures],
  )

  const filteredSignatures = useMemo(() => {
    return signatures.filter((sig) => {
      const matchesSearch =
        sig.entry.toLowerCase().includes(searchTerm.toLowerCase()) ||
        sig.signer.toLowerCase().includes(searchTerm.toLowerCase()) ||
        sig.id.toLowerCase().includes(searchTerm.toLowerCase())

      const matchesMethod = methodFilter === 'all' || sig.method === methodFilter

      return matchesSearch && matchesMethod
    })
  }, [signatures, searchTerm, methodFilter])

  const stats = useMemo(() => ({
    total: signatures.length,
    methods: new Set(signatures.map((s) => s.method)).size,
    signers: new Set(signatures.map((s) => s.signer)).size,
  }), [signatures])

  const handleViewDetails = (signature: SignatureVM) => {
    setSelectedSignature(signature)
    setShowDetailsDialog(true)
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-rose-500 to-pink-500 rounded-xl flex items-center justify-center">
            <PenTool className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">E-Signatures</h1>
            <p className="text-gray-600 mt-1">21 CFR Part 11 signature ledger for signed ELN entries</p>
          </div>
        </div>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total Signatures</p>
              <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
            </div>
            <PenTool className="w-8 h-8 text-rose-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Signers</p>
              <p className="text-2xl font-bold text-blue-600">{stats.signers}</p>
            </div>
            <User className="w-8 h-8 text-blue-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Methods</p>
              <p className="text-2xl font-bold text-green-600">{stats.methods}</p>
            </div>
            <CheckCircle className="w-8 h-8 text-green-500" />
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
              placeholder="Search by entry, signer, or signature ID..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="pl-10"
            />
          </div>
          <Select value={methodFilter} onValueChange={setMethodFilter}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Methods</SelectItem>
              {methodOptions.map((method) => (
                <SelectItem key={method} value={method}>{method}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </Card>

      {/* Signatures */}
      <div className="space-y-4">
        {filteredSignatures.map((sig) => (
          <Card key={sig.id} className="p-6">
            <div className="flex items-start justify-between mb-4">
              <div className="flex-1">
                <div className="flex items-center gap-2 mb-2 flex-wrap">
                  <h3 className="text-lg font-semibold text-gray-900">{sig.entry}</h3>
                  <Badge className="bg-purple-100 text-purple-800">{sig.method}</Badge>
                  <Badge className="bg-green-100 text-green-800">
                    <CheckCircle className="w-3 h-3 mr-1" />
                    {sig.status}
                  </Badge>
                </div>
                <p className="text-sm text-gray-500 mb-3 font-mono">
                  Signature ID: {sig.id}
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
              <div className="bg-gray-50 rounded-lg p-4">
                <p className="text-xs text-gray-500 uppercase font-medium mb-2">Signer</p>
                <div className="flex items-center gap-2 text-sm">
                  <User className="w-4 h-4 text-gray-400" />
                  <span className="font-medium text-gray-900">{sig.signer}</span>
                </div>
              </div>

              <div className="bg-gray-50 rounded-lg p-4">
                <p className="text-xs text-gray-500 uppercase font-medium mb-2">Signed At</p>
                <div className="flex items-center gap-2 text-sm">
                  <Calendar className="w-4 h-4 text-gray-400" />
                  <span className="font-medium text-gray-900">{sig.signedAt}</span>
                </div>
              </div>
            </div>

            <div className="flex gap-2 pt-4 border-t border-gray-200">
              <Button
                variant="outline"
                size="sm"
                onClick={() => handleViewDetails(sig)}
                className="text-rose-600 hover:text-rose-900"
              >
                View Details
              </Button>
            </div>
          </Card>
        ))}

        {isLoading && (
          <Card className="p-12 text-center">
            <Loader2 className="w-8 h-8 text-gray-400 mx-auto mb-4 animate-spin" />
            <p className="text-gray-500">Loading signatures…</p>
          </Card>
        )}

        {isError && !isLoading && (
          <Card className="p-12 text-center">
            <AlertCircle className="w-12 h-12 text-red-400 mx-auto mb-4 opacity-60" />
            <p className="text-lg font-medium text-red-600 mb-2">Could not load signatures</p>
            <p className="text-sm text-gray-500">{getErrorMessage(error)}</p>
          </Card>
        )}

        {!isLoading && !isError && filteredSignatures.length === 0 && (
          <Card className="p-12 text-center">
            <FileText className="w-12 h-12 text-gray-400 mx-auto mb-4" />
            <p className="text-gray-500">
              {searchTerm || methodFilter !== 'all'
                ? 'No signatures match your search or filters'
                : 'No e-signatures yet — sign an ELN entry to create one.'}
            </p>
          </Card>
        )}
      </div>

      {/* Details Dialog */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-2xl">
          <DialogHeader>
            <DialogTitle>Signature Details</DialogTitle>
            <DialogDescription>
              Signature ID: {selectedSignature?.id}
            </DialogDescription>
          </DialogHeader>

          {selectedSignature && (
            <div className="space-y-4">
              <div>
                <h3 className="text-lg font-bold text-gray-900 mb-2">{selectedSignature.entry}</h3>
                <div className="flex flex-wrap gap-2 mb-4">
                  <Badge className="bg-purple-100 text-purple-800">{selectedSignature.method}</Badge>
                  <Badge className="bg-green-100 text-green-800">{selectedSignature.status}</Badge>
                </div>
              </div>

              <div className="border-t border-gray-200 pt-4">
                <div className="grid grid-cols-2 gap-4 mb-4">
                  <div>
                    <p className="text-sm font-medium text-gray-500">Signer</p>
                    <p className="text-base text-gray-900">{selectedSignature.signer}</p>
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-500">Method</p>
                    <p className="text-base text-gray-900">{selectedSignature.method}</p>
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-500">Signed At</p>
                    <p className="text-base text-gray-900">{selectedSignature.signedAt}</p>
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-500">Signature Artifact</p>
                    <p className="text-base text-gray-900">
                      {selectedSignature.hasBlob ? 'Stored' : '—'}
                    </p>
                  </div>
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
