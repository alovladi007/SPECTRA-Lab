import React, { useRef, useState } from 'react'

// Keep a pending local read from overwriting a newer selection or edit.
export function useQuantumImport(apply: (raw: string) => void) {
  const [message, setMessage] = useState('')
  const [loading, setLoading] = useState(false)
  const attempted = useRef(0)
  function cancel() {
    attempted.current++
    setMessage('')
    setLoading(false)
  }
  async function load(file: File) {
    const request = ++attempted.current
    setMessage('')
    setLoading(true)
    try {
      if (file.size > 2 * 1024 * 1024)
        throw Error('Select a quantum run under 2 MiB.')
      const raw = await file.text()
      if (request !== attempted.current) return
      apply(raw)
      setMessage('Recomputed the saved run and restored its settings.')
    } catch (error) {
      if (request === attempted.current)
        setMessage(
          error instanceof Error && !(error instanceof SyntaxError)
            ? error.message
            : 'Choose a valid run JSON. The current settings are unchanged.',
        )
    } finally {
      if (request === attempted.current) setLoading(false)
    }
  }
  return { loading, load, cancel, message: loading ? 'Checking run…' : message }
}

export function RunPicker({
  label,
  reader,
}: {
  label: string
  reader: ReturnType<typeof useQuantumImport>
}) {
  return (
    <label>
      {label}
      <input
        type="file"
        accept=".json,application/json"
        disabled={reader.loading}
        onChange={(e) => {
          const file = e.target.files?.[0]
          e.target.value = ''
          if (file) void reader.load(file)
        }}
      />
    </label>
  )
}
