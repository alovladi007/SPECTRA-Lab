'use client'

import React, { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Search, Bell, User, Settings, LogOut, HelpCircle, Command } from 'lucide-react'
import { useAuth } from '@/stores'
import { limsAPI } from '@/lib/api-client'
import { CommandPalette } from './CommandPalette'

// Relative "3m ago" formatting for notification timestamps.
function timeAgo(iso: string): string {
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000)
  if (seconds < 60) return 'just now'
  const minutes = seconds / 60
  if (minutes < 60) return `${Math.floor(minutes)}m ago`
  const hours = minutes / 60
  if (hours < 24) return `${Math.floor(hours)}h ago`
  return `${Math.floor(hours / 24)}d ago`
}

// Format a role slug (admin/pi/engineer/technician/viewer) for display.
function formatRole(role?: string): string {
  if (!role) return ''
  if (role === 'pi') return 'Principal Investigator'
  return role.charAt(0).toUpperCase() + role.slice(1)
}

// Initials from the user's name, e.g. "Ada Lovelace" → "AL", "admin" → "AD".
function initials(name?: string): string {
  if (!name) return '?'
  const parts = name.trim().split(/\s+/)
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase()
  return name.slice(0, 2).toUpperCase()
}

export function AppHeader() {
  const router = useRouter()
  const { user, logout } = useAuth()
  const [showNotifications, setShowNotifications] = useState(false)
  const [showUserMenu, setShowUserMenu] = useState(false)
  const [showSearch, setShowSearch] = useState(false)

  // Global ⌘K / Ctrl+K opens the search palette from anywhere.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setShowSearch(s => !s)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Phase 6.2: the real feed — run completions, SPC violations, and
  // calibration-due events persisted by the workers. Refetches every 60s so
  // the badge stays honest without hammering the API.
  const queryClient = useQueryClient()
  const { data: notificationData } = useQuery({
    queryKey: ['notifications'],
    queryFn: () => limsAPI.notifications.list({ limit: 20 }),
    refetchInterval: 60_000,
    enabled: !!user,
  })
  const notifications = notificationData?.notifications ?? []
  const unreadCount = notificationData?.unread_count ?? 0

  const markRead = async (id: string) => {
    await limsAPI.notifications.markRead(id)
    queryClient.invalidateQueries({ queryKey: ['notifications'] })
  }
  const markAllRead = async () => {
    await limsAPI.notifications.markAllRead()
    queryClient.invalidateQueries({ queryKey: ['notifications'] })
  }

  const displayName = user?.name || 'Account'
  const displayRole = formatRole(user?.role) || 'Signed in'
  const displayEmail = user?.email || ''

  const handleSignOut = () => {
    logout()
    router.push('/login')
  }

  return (
    <header className="bg-white border-b border-gray-200 px-6 py-4">
      <div className="flex items-center justify-between">
        {/* Search — opens the global command palette (real search lives there) */}
        <div className="flex-1 max-w-2xl">
          <button
            type="button"
            onClick={() => setShowSearch(true)}
            className="relative w-full text-left"
            data-testid="header-search-trigger"
          >
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-5 h-5 text-gray-400" />
            <span className="block w-full pl-10 pr-4 py-2 border border-gray-300 rounded-lg text-gray-400 hover:border-gray-400 transition-colors">
              Search samples, runs, recipes, equipment…
            </span>
            <kbd className="absolute right-3 top-1/2 -translate-y-1/2 px-2 py-1 text-xs bg-gray-100 border border-gray-300 rounded">
              ⌘K
            </kbd>
          </button>
        </div>

        <CommandPalette open={showSearch} onClose={() => setShowSearch(false)} />

        {/* Right Side */}
        <div className="flex items-center gap-4 ml-6">
          {/* Quick Actions */}
          <button
            onClick={() => setShowSearch(true)}
            title="Command palette (⌘K)"
            className="p-2 text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded-lg transition-colors"
          >
            <Command className="w-5 h-5" />
          </button>

          <button className="p-2 text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded-lg transition-colors">
            <HelpCircle className="w-5 h-5" />
          </button>

          {/* Notifications */}
          <div className="relative">
            <button
              onClick={() => {
                setShowNotifications(!showNotifications)
                setShowUserMenu(false)
              }}
              className="relative p-2 text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded-lg transition-colors"
            >
              <Bell className="w-5 h-5" />
              {unreadCount > 0 && (
                <span className="absolute -top-1 -right-1 w-5 h-5 bg-red-500 text-white text-xs font-bold rounded-full flex items-center justify-center">
                  {unreadCount}
                </span>
              )}
            </button>

            {/* Notifications Dropdown */}
            {showNotifications && (
              <div className="absolute right-0 mt-2 w-96 bg-white rounded-lg shadow-lg border border-gray-200 z-50">
                <div className="px-4 py-3 border-b border-gray-200 flex items-center justify-between">
                  <h3 className="font-semibold text-gray-900">Notifications</h3>
                  {unreadCount > 0 && (
                    <button
                      onClick={markAllRead}
                      className="text-xs text-blue-600 hover:text-blue-700"
                    >
                      Mark all as read
                    </button>
                  )}
                </div>
                <div className="max-h-96 overflow-y-auto" data-testid="notification-list">
                  {notifications.length === 0 && (
                    <div className="px-4 py-8 text-center text-sm text-gray-500">
                      No notifications
                    </div>
                  )}
                  {notifications.map(notification => (
                    <button
                      key={notification.id}
                      onClick={() => !notification.read_at && markRead(notification.id)}
                      className={`w-full text-left px-4 py-3 border-b border-gray-100 hover:bg-gray-50 ${
                        !notification.read_at ? 'bg-blue-50/50' : ''
                      }`}
                    >
                      <div className="flex items-start gap-3">
                        <div className={`mt-1 w-2 h-2 rounded-full flex-shrink-0 ${
                          notification.severity === 'warning' ? 'bg-yellow-500' :
                          notification.severity === 'success' ? 'bg-green-500' :
                          'bg-blue-500'
                        }`} />
                        <div className="flex-1 min-w-0">
                          <p className="text-sm font-medium text-gray-900">{notification.title}</p>
                          {notification.message && (
                            <p className="text-sm text-gray-600 mt-1">{notification.message}</p>
                          )}
                          <p className="text-xs text-gray-400 mt-1">{timeAgo(notification.created_at)}</p>
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* User Menu */}
          <div className="relative">
            <button
              onClick={() => {
                setShowUserMenu(!showUserMenu)
                setShowNotifications(false)
              }}
              className="flex items-center gap-3 p-2 hover:bg-gray-100 rounded-lg transition-colors"
            >
              <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-purple-600 rounded-full flex items-center justify-center">
                <span className="text-white text-sm font-semibold">{initials(user?.name)}</span>
              </div>
              <div className="text-left hidden md:block">
                <p className="text-sm font-medium text-gray-900">{displayName}</p>
                <p className="text-xs text-gray-500">{displayRole}</p>
              </div>
            </button>

            {/* User Dropdown */}
            {showUserMenu && (
              <div className="absolute right-0 mt-2 w-56 bg-white rounded-lg shadow-lg border border-gray-200 z-50">
                <div className="px-4 py-3 border-b border-gray-200">
                  <p className="text-sm font-medium text-gray-900">{displayName}</p>
                  <p className="text-sm text-gray-500">{displayEmail}</p>
                </div>
                <div className="py-2">
                  <button className="w-full flex items-center gap-3 px-4 py-2 text-sm text-gray-700 hover:bg-gray-100">
                    <User className="w-4 h-4" />
                    Profile
                  </button>
                  <button className="w-full flex items-center gap-3 px-4 py-2 text-sm text-gray-700 hover:bg-gray-100">
                    <Settings className="w-4 h-4" />
                    Settings
                  </button>
                  <button className="w-full flex items-center gap-3 px-4 py-2 text-sm text-gray-700 hover:bg-gray-100">
                    <HelpCircle className="w-4 h-4" />
                    Help & Support
                  </button>
                </div>
                <div className="border-t border-gray-200 py-2">
                  <button
                    onClick={handleSignOut}
                    className="w-full flex items-center gap-3 px-4 py-2 text-sm text-red-600 hover:bg-red-50"
                  >
                    <LogOut className="w-4 h-4" />
                    Sign Out
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  )
}
