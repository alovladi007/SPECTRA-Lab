'use client'
import { useState } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { FileText, Download, Loader2, CheckCircle, AlertCircle } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { limsAPI, getErrorMessage, type LimsReportType } from '@/lib/api-client'

export default function ReportsPage() {
  const [selectedKey, setSelectedKey] = useState<string | null>(null)
  const [format, setFormat] = useState<'pdf' | 'csv'>('pdf')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')

  const {
    data: reportTypes,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['lims', 'reportTypes'],
    queryFn: () => limsAPI.reports.types(),
  })

  const types: LimsReportType[] = reportTypes ?? []
  const selectedType = types.find((t) => t.key === selectedKey) ?? null
  const availableFormats = selectedType?.formats ?? []

  const generate = useMutation({
    mutationFn: () =>
      limsAPI.reports.generate({
        report_type: selectedKey as string,
        format,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
      }),
  })

  const handleSelect = (type: LimsReportType) => {
    setSelectedKey(type.key)
    // Reset format to a value this type supports.
    const fmts = type.formats ?? []
    if (!fmts.includes(format)) {
      setFormat((fmts[0] as 'pdf' | 'csv') ?? 'pdf')
    }
    generate.reset()
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-cyan-500 to-blue-500 rounded-xl flex items-center justify-center">
          <FileText className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Generate a Report</h1>
          <p className="text-gray-600 mt-1">
            Build and download a report live from your current LIMS data
          </p>
        </div>
      </div>

      {/* Honest explanatory note */}
      <Card className="p-4 bg-cyan-50 border-cyan-200">
        <p className="text-sm text-cyan-900">
          Reports are generated live from your organization&apos;s current LIMS
          data and streamed to your browser as a download. Nothing is stored
          server-side &mdash; there is no report history to browse.
        </p>
      </Card>

      {/* Loading state */}
      {isLoading && (
        <Card className="p-12 text-center">
          <Loader2 className="w-8 h-8 text-cyan-500 mx-auto mb-4 animate-spin" />
          <p className="text-gray-500">Loading report types&hellip;</p>
        </Card>
      )}

      {/* Error state */}
      {isError && (
        <Card className="p-6 bg-red-50 border-red-200">
          <div className="flex items-start gap-2">
            <AlertCircle className="w-5 h-5 text-red-600 mt-0.5" />
            <div>
              <p className="text-sm font-medium text-red-800">
                Could not load report types
              </p>
              <p className="text-sm text-red-700 mt-1">{getErrorMessage(error)}</p>
            </div>
          </div>
        </Card>
      )}

      {/* Report type cards */}
      {!isLoading && !isError && (
        <>
          {types.length === 0 ? (
            <Card className="p-12 text-center">
              <FileText className="w-12 h-12 text-gray-400 mx-auto mb-4" />
              <p className="text-gray-500">No report types are available.</p>
            </Card>
          ) : (
            <div>
              <h2 className="text-lg font-semibold text-gray-900 mb-3">
                1. Choose a report
              </h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {types.map((type) => {
                  const isSelected = type.key === selectedKey
                  return (
                    <button
                      key={type.key}
                      type="button"
                      onClick={() => handleSelect(type)}
                      className={`text-left rounded-xl border p-5 transition-all ${
                        isSelected
                          ? 'border-cyan-500 ring-2 ring-cyan-200 bg-cyan-50'
                          : 'border-gray-200 bg-white hover:border-cyan-300 hover:shadow-md'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-2">
                        <FileText
                          className={`w-6 h-6 ${
                            isSelected ? 'text-cyan-600' : 'text-gray-400'
                          }`}
                        />
                        {isSelected && (
                          <CheckCircle className="w-5 h-5 text-cyan-600" />
                        )}
                      </div>
                      <h3 className="text-base font-semibold text-gray-900">
                        {type.label}
                      </h3>
                      <p className="text-sm text-gray-600 mt-1">
                        {type.description}
                      </p>
                      <div className="flex flex-wrap gap-1 mt-3">
                        {(type.formats ?? []).map((f) => (
                          <Badge key={f} variant="outline">
                            {f.toUpperCase()}
                          </Badge>
                        ))}
                      </div>
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          {/* Generate panel */}
          {selectedType && (
            <Card className="p-6 space-y-5">
              <h2 className="text-lg font-semibold text-gray-900">
                2. Configure &amp; generate
                <span className="text-gray-500 font-normal">
                  {' '}
                  &mdash; {selectedType.label}
                </span>
              </h2>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                  <label htmlFor="reports-format" className="text-sm font-medium text-gray-700 mb-1 block">
                    Format
                  </label>
                  <Select
                    value={format}
                    onValueChange={(value) => setFormat(value as 'pdf' | 'csv')}
                  >
                    <SelectTrigger id="reports-format">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {availableFormats.map((f) => (
                        <SelectItem key={f} value={f}>
                          {f.toUpperCase()}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div>
                  <label htmlFor="reports-from" className="text-sm font-medium text-gray-700 mb-1 block">
                    Date From{' '}
                    <span className="text-gray-400 font-normal">(optional)</span>
                  </label>
                  <Input id="reports-from"
                    type="date"
                    value={dateFrom}
                    onChange={(e) => setDateFrom(e.target.value)}
                  />
                </div>

                <div>
                  <label htmlFor="reports-to" className="text-sm font-medium text-gray-700 mb-1 block">
                    Date To{' '}
                    <span className="text-gray-400 font-normal">(optional)</span>
                  </label>
                  <Input id="reports-to"
                    type="date"
                    value={dateTo}
                    onChange={(e) => setDateTo(e.target.value)}
                  />
                </div>
              </div>

              <div className="flex items-center gap-3 pt-2">
                <Button
                  onClick={() => generate.mutate()}
                  disabled={generate.isPending}
                  className="flex items-center gap-2"
                >
                  {generate.isPending ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Generating&hellip;
                    </>
                  ) : (
                    <>
                      <Download className="w-4 h-4" />
                      Generate &amp; Download
                    </>
                  )}
                </Button>
              </div>

              {generate.isError && (
                <div className="bg-red-50 border border-red-200 rounded-lg p-3">
                  <p className="text-sm text-red-800 flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
                    {getErrorMessage(generate.error)}
                  </p>
                </div>
              )}

              {generate.isSuccess && (
                <div className="bg-green-50 border border-green-200 rounded-lg p-3">
                  <p className="text-sm text-green-800 flex items-center gap-2">
                    <CheckCircle className="w-4 h-4 shrink-0" />
                    Downloaded {generate.data}
                  </p>
                </div>
              )}
            </Card>
          )}
        </>
      )}
    </div>
  )
}
