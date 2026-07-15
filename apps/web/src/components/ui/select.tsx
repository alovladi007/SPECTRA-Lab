'use client'

import React from 'react'

interface SelectProps {
  value?: string
  defaultValue?: string
  onValueChange?: (value: string) => void
  disabled?: boolean
  children: React.ReactNode
  className?: string
  name?: string
}

interface SelectItemProps extends React.HTMLAttributes<HTMLDivElement> {
  value: string
  children: React.ReactNode
}

const SelectContext = React.createContext<{
  value?: string
  onValueChange?: (value: string) => void
  open: boolean
  setOpen: (open: boolean) => void
} | null>(null)

export const Select = ({
  value,
  defaultValue,
  onValueChange,
  disabled,
  children,
  className = '',
}: SelectProps) => {
  const [open, setOpen] = React.useState(false)
  // Uncontrolled usage (defaultValue without value) tracks its own state.
  const [internal, setInternal] = React.useState(defaultValue)
  const effective = value !== undefined ? value : internal
  const handleChange = (v: string) => {
    if (value === undefined) setInternal(v)
    onValueChange?.(v)
  }

  return (
    <SelectContext.Provider value={{ value: effective, onValueChange: handleChange, open, setOpen }}>
      <div className={`relative ${className}`}>
        {React.Children.map(children, (child) => {
          if (React.isValidElement(child) && child.type === SelectTrigger) {
            return React.cloneElement(child, { disabled } as any)
          }
          return child
        })}
      </div>
    </SelectContext.Provider>
  )
}

interface SelectTriggerProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  children?: React.ReactNode
}

export const SelectTrigger = ({ children, disabled, className = '', ...props }: SelectTriggerProps) => {
  const context = React.useContext(SelectContext)

  return (
    <button
      type="button"
      onClick={() => context?.setOpen(!context.open)}
      disabled={disabled}
      className={`w-full px-3 py-2 border border-gray-300 dark:border-gray-700 rounded-lg bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100 text-left focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-between ${className}`}
      {...props}
    >
      {children}
      <svg className="w-4 h-4 ml-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
      </svg>
    </button>
  )
}

export const SelectValue = ({ placeholder, className = '' }: { placeholder?: string; className?: string } = {}) => {
  const context = React.useContext(SelectContext)
  return (
    <span className={`text-gray-900 dark:text-gray-100 ${className}`}>
      {context?.value || placeholder || 'Select...'}
    </span>
  )
}

export const SelectContent = ({ children, className = '' }: { children: React.ReactNode; className?: string }) => {
  const context = React.useContext(SelectContext)

  if (!context?.open) return null

  return (
    <>
      {/* Click-outside dismiss layer — same rationale as Dialog backdrop. */}
      {/* eslint-disable-next-line jsx-a11y/click-events-have-key-events, jsx-a11y/no-static-element-interactions */}
      <div
        aria-hidden="true"
        className="fixed inset-0 z-40"
        onClick={() => context.setOpen(false)}
      />
      <div
        role="listbox"
        className={`absolute z-50 w-full mt-1 bg-white dark:bg-gray-900 border border-gray-300 dark:border-gray-700 rounded-lg shadow-lg max-h-60 overflow-auto ${className}`}
      >
        {children}
      </div>
    </>
  )
}

export const SelectItem = ({ value, children, className = '', ...props }: SelectItemProps) => {
  const context = React.useContext(SelectContext)
  const isSelected = context?.value === value

  const handleSelect = () => {
    context?.onValueChange?.(value)
    context?.setOpen(false)
  }

  return (
    <div
      role="option"
      aria-selected={isSelected}
      tabIndex={0}
      onClick={handleSelect}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          handleSelect()
        }
      }}
      className={`px-3 py-2 cursor-pointer hover:bg-gray-100 focus:outline-none focus:bg-gray-100 ${
        isSelected ? 'bg-blue-50 !text-blue-600 font-semibold' : '!text-gray-900 dark:!text-gray-100'
      } ${className}`}
      {...props}
    >
      {children}
    </div>
  )
}
