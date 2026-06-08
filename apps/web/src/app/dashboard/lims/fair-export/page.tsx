'use client'

import { useState } from 'react'
import { Database, Download, Loader2, Play, Shield, Globe, FileText, AlertCircle } from 'lucide-react'
import { fairAPI, getErrorMessage, type FAIRPackage } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Label } from '@/components/ui/label'

// Trigger a client-side file download from in-memory content (no backend round-trip).
function downloadFile(filename: string, content: string, type: string) {
  const blob = new Blob([content], { type })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
}

// Stringify a metadata object defensively — the backend returns objects, but
// guard against anything unexpected so we never throw in render.
function safeStringify(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2)
  } catch {
    return String(value)
  }
}

export default function FAIRExportPage() {
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [creators, setCreators] = useState('')
  const [organization, setOrganization] = useState('SPECTRA-Lab')
  const [processType, setProcessType] = useState('characterization')
  const [lotId, setLotId] = useState('')
  const [waferId, setWaferId] = useState('')
  const [recipeId, setRecipeId] = useState('')

  const [result, setResult] = useState<FAIRPackage | null>(null)
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  // Split the comma-separated creators input into a trimmed, non-empty list.
  const creatorList = creators
    .split(',')
    .map((c) => c.trim())
    .filter(Boolean)

  const canSubmit =
    title.trim().length > 0 && description.trim().length > 0 && creatorList.length > 0

  const handleGenerate = async () => {
    setError(null)
    if (!canSubmit) {
      setError(
        new Error('Title, Description, and at least one creator are required.'),
      )
      return
    }
    setIsPending(true)
    try {
      const pkg = await fairAPI.exportPackage({
        title: title.trim(),
        description: description.trim(),
        creators: creatorList,
        organization: organization.trim() || undefined,
        process_type: processType.trim() || undefined,
        lot_id: lotId.trim() || undefined,
        wafer_id: waferId.trim() || undefined,
        recipe_id: recipeId.trim() || undefined,
      })
      setResult(pkg)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const jsonLd = result ? safeStringify(result.json_ld) : ''
  const roCrate = result ? safeStringify(result.ro_crate) : ''
  const dataciteXml = result ? String(result.datacite_xml ?? '') : ''
  const checksum = result ? String(result.checksum_sha256 ?? '') : ''

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-indigo-500 to-purple-500 rounded-xl flex items-center justify-center">
          <Database className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">FAIR Data Export</h1>
          <p className="text-gray-600 mt-1">
            Generate a FAIR-compliant data package — JSON-LD, RO-Crate, DataCite XML, and a
            SHA-256 checksum — computed by the analysis backend.
          </p>
        </div>
      </div>

      {/* FAIR Principles Info */}
      <div className="bg-gradient-to-r from-indigo-50 to-purple-50 rounded-lg border border-indigo-200 p-6">
        <h3 className="text-lg font-semibold text-indigo-900 mb-3">FAIR Data Principles</h3>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="flex items-start gap-2">
            <Shield className="w-5 h-5 text-indigo-600 mt-0.5" />
            <div>
              <p className="font-medium text-indigo-900">Findable</p>
              <p className="text-sm text-indigo-700">Metadata and data should be easy to find</p>
            </div>
          </div>
          <div className="flex items-start gap-2">
            <Globe className="w-5 h-5 text-indigo-600 mt-0.5" />
            <div>
              <p className="font-medium text-indigo-900">Accessible</p>
              <p className="text-sm text-indigo-700">Once found, know how to access the data</p>
            </div>
          </div>
          <div className="flex items-start gap-2">
            <FileText className="w-5 h-5 text-indigo-600 mt-0.5" />
            <div>
              <p className="font-medium text-indigo-900">Interoperable</p>
              <p className="text-sm text-indigo-700">Data can be integrated with other data</p>
            </div>
          </div>
          <div className="flex items-start gap-2">
            <Database className="w-5 h-5 text-indigo-600 mt-0.5" />
            <div>
              <p className="font-medium text-indigo-900">Reusable</p>
              <p className="text-sm text-indigo-700">Data can be used in future research</p>
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Generate a FAIR data package</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="title">Title *</Label>
              <Input
                id="title"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Silicon wafer characterization dataset"
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="description">Description *</Label>
              <Textarea
                id="description"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Describe the dataset, instrument, and methods…"
                rows={4}
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="creators">Creators * (comma-separated)</Label>
              <Input
                id="creators"
                value={creators}
                onChange={(e) => setCreators(e.target.value)}
                placeholder="Ada Lovelace, Alan Turing"
              />
              <p className="text-xs text-muted-foreground">
                {creatorList.length === 0
                  ? 'Enter one or more creator names, separated by commas.'
                  : `${creatorList.length} creator${creatorList.length === 1 ? '' : 's'}: ${creatorList.join(', ')}`}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="organization">Organization</Label>
                <Input
                  id="organization"
                  value={organization}
                  onChange={(e) => setOrganization(e.target.value)}
                  placeholder="SPECTRA-Lab"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="process-type">Process type</Label>
                <Input
                  id="process-type"
                  value={processType}
                  onChange={(e) => setProcessType(e.target.value)}
                  placeholder="characterization"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="space-y-2">
                <Label htmlFor="lot-id">Lot ID</Label>
                <Input
                  id="lot-id"
                  value={lotId}
                  onChange={(e) => setLotId(e.target.value)}
                  placeholder="Optional"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="wafer-id">Wafer ID</Label>
                <Input
                  id="wafer-id"
                  value={waferId}
                  onChange={(e) => setWaferId(e.target.value)}
                  placeholder="Optional"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="recipe-id">Recipe ID</Label>
                <Input
                  id="recipe-id"
                  value={recipeId}
                  onChange={(e) => setRecipeId(e.target.value)}
                  placeholder="Optional"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <Button
                onClick={handleGenerate}
                disabled={isPending || !canSubmit}
                className="flex items-center gap-2"
              >
                {isPending ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Play className="w-4 h-4" />
                )}
                Generate FAIR Package
              </Button>
            </div>

            {error != null && (
              <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" />
                <span>{getErrorMessage(error)}</span>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Results panel */}
        <Card>
          <CardHeader>
            <CardTitle>Package</CardTitle>
          </CardHeader>
          <CardContent>
            {!result && !isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Database className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Fill in the dataset metadata and click Generate to build a FAIR package.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Generating FAIR package…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                {/* Summary */}
                <div className="rounded-lg border p-4 space-y-3">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h3 className="text-lg font-semibold text-gray-900">{result.title}</h3>
                    <Badge variant="outline">{result.license}</Badge>
                  </div>
                  <div className="grid grid-cols-1 gap-2 text-sm">
                    <div>
                      <p className="text-xs font-medium text-muted-foreground uppercase">
                        Dataset ID
                      </p>
                      <p className="font-mono break-all">{result.dataset_id}</p>
                    </div>
                    <div>
                      <p className="text-xs font-medium text-muted-foreground uppercase">
                        SHA-256 checksum
                      </p>
                      <p className="font-mono break-all text-xs">{checksum}</p>
                    </div>
                  </div>
                </div>

                {/* JSON-LD */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium">JSON-LD</p>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() =>
                        downloadFile(
                          `${result.dataset_id}.jsonld`,
                          jsonLd,
                          'application/ld+json',
                        )
                      }
                      className="flex items-center gap-2"
                    >
                      <Download className="w-4 h-4" />
                      Download JSON-LD
                    </Button>
                  </div>
                  <pre className="max-h-64 overflow-auto rounded-lg border bg-gray-50 p-3 text-xs font-mono">
                    {jsonLd}
                  </pre>
                </div>

                {/* DataCite XML */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium">DataCite XML</p>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() =>
                        downloadFile(
                          `${result.dataset_id}-datacite.xml`,
                          dataciteXml,
                          'application/xml',
                        )
                      }
                      className="flex items-center gap-2"
                    >
                      <Download className="w-4 h-4" />
                      Download DataCite XML
                    </Button>
                  </div>
                  <pre className="max-h-64 overflow-auto rounded-lg border bg-gray-50 p-3 text-xs font-mono">
                    {dataciteXml}
                  </pre>
                </div>

                {/* RO-Crate */}
                <div className="space-y-2">
                  <p className="text-sm font-medium">RO-Crate metadata</p>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() =>
                      downloadFile(
                        `${result.dataset_id}-ro-crate-metadata.json`,
                        roCrate,
                        'application/json',
                      )
                    }
                    className="flex items-center gap-2"
                  >
                    <Download className="w-4 h-4" />
                    Download RO-Crate
                  </Button>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
