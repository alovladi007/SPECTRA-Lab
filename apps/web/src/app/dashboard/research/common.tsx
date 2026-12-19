import React from 'react'
import { Download } from 'lucide-react'
export const fmt = (n: number) => n.toLocaleString('en-US')
export const pct = (n: number, digits = 2) => (100 * n).toFixed(digits) + '%'
export const mean = (values: number[]) =>
  values.reduce((a, b) => a + b, 0) / values.length
export function save(name: string, body: string, mime = 'text/plain') {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([body], { type: mime }))
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 5000)
}
export function Export({
  label = 'Export JSON',
  action,
}: {
  label?: string
  action: () => void
}) {
  return (
    <button type="button" className="sp-action" onClick={action}>
      <Download size={15} />
      {label}
    </button>
  )
}
export function Range({
  label,
  min,
  max,
  value,
  change,
  unit = '',
  step = 1,
}: {
  label: string
  min: number
  max: number
  value: number
  change: (n: number) => void
  unit?: string
  step?: number
}) {
  return (
    <label className="sp-range">
      <span>
        {label}
        <b>
          {value} {unit}
        </b>
      </span>
      <input
        aria-label={label}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => change(+e.target.value)}
      />
    </label>
  )
}
export function Stat({
  label,
  value,
  detail,
}: {
  label: string
  value: string
  detail?: string
}) {
  return (
    <div className="sp-stat">
      <span>{label}</span>
      <b>{value}</b>
      {detail && <small>{detail}</small>}
    </div>
  )
}
export function Reference({
  href,
  children,
}: {
  href: string
  children: React.ReactNode
}) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {children} ↗
    </a>
  )
}
