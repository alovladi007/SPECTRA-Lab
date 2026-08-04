'use client'

import { useState, useMemo } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Users, Search, Shield, CheckCircle2, XCircle,
  Eye, Key, Clock, Loader2, AlertCircle, UserPlus, Mail
} from 'lucide-react'
import { limsAPI, getErrorMessage, type LimsUser } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'

// View model the cards render. Backed by the real LIMS user shape
// (GET /api/v1/lims/users). Fields the legacy mock invented but the backend
// does not track (username, first/last name split, department, per-user
// permission arrays) are shown honestly as "—"/hidden rather than fabricated.
interface UserVM {
  id: string
  name: string
  email: string
  role: string
  status: 'Active' | 'Inactive'
  lastLogin: string
  created: string
}

// Title-Case a backend role string ('admin' | 'engineer' | 'pi' | 'lab_manager'
// | …) for display.
function titleCase(role: string): string {
  return role
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ')
}

// Map a real LimsUser onto the card view model.
function toUserVM(u: LimsUser): UserVM {
  return {
    id: u.id,
    name: u.name,
    email: u.email,
    role: u.role,
    status: u.is_active ? 'Active' : 'Inactive',
    lastLogin: u.last_login ? u.last_login.slice(0, 10) : 'Never',
    created: u.created_at ? u.created_at.slice(0, 10) : '—',
  }
}

export default function UsersPage() {
  const [searchQuery, setSearchQuery] = useState('')
  const [filterRole, setFilterRole] = useState<string>('all')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [selectedUser, setSelectedUser] = useState<UserVM | null>(null)
  const [showDetailsDialog, setShowDetailsDialog] = useState(false)

  // Phase 7b: admin actions (invite + role/status changes). The backend
  // enforces admin-only and self-protection; UI errors surface verbatim.
  const queryClient = useQueryClient()
  const [showInviteDialog, setShowInviteDialog] = useState(false)
  const [inviteEmail, setInviteEmail] = useState('')
  const [inviteName, setInviteName] = useState('')
  const [inviteRole, setInviteRole] = useState('viewer')
  const [inviteSent, setInviteSent] = useState(false)
  const [actionError, setActionError] = useState('')

  const invalidateUsers = () => queryClient.invalidateQueries({ queryKey: ['lims', 'users'] })

  const inviteMutation = useMutation({
    mutationFn: () =>
      limsAPI.users.create({ email: inviteEmail, name: inviteName, role: inviteRole }),
    onSuccess: () => {
      setInviteSent(true)
      setActionError('')
      invalidateUsers()
    },
    onError: (err) => setActionError(getErrorMessage(err)),
  })

  const updateMutation = useMutation({
    mutationFn: (vars: { id: string; data: { role?: string; is_active?: boolean } }) =>
      limsAPI.users.update(vars.id, vars.data),
    onSuccess: (updated) => {
      setActionError('')
      setSelectedUser(toUserVM(updated))
      invalidateUsers()
    },
    onError: (err) => setActionError(getErrorMessage(err)),
  })

  const openInvite = () => {
    setInviteEmail('')
    setInviteName('')
    setInviteRole('viewer')
    setInviteSent(false)
    setActionError('')
    setShowInviteDialog(true)
  }

  // Real users from the LIMS service (read-only list).
  const {
    data: rawUsers,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['lims', 'users'],
    queryFn: () => limsAPI.users.list(),
  })
  const users: UserVM[] = useMemo(
    () => (rawUsers ?? []).map(toUserVM),
    [rawUsers],
  )

  // Roles present in the data, for the filter dropdown.
  const roleOptions = useMemo(
    () => Array.from(new Set(users.map((u) => u.role))).sort(),
    [users],
  )

  // Filter users
  const filteredUsers = useMemo(() => {
    return users.filter((user) => {
      const matchesSearch =
        user.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        user.email.toLowerCase().includes(searchQuery.toLowerCase()) ||
        user.role.toLowerCase().includes(searchQuery.toLowerCase())

      const matchesRole = filterRole === 'all' || user.role === filterRole
      const matchesStatus = filterStatus === 'all' || user.status === filterStatus

      return matchesSearch && matchesRole && matchesStatus
    })
  }, [users, searchQuery, filterRole, filterStatus])

  // Statistics
  const stats = useMemo(() => ({
    total: users.length,
    active: users.filter((u) => u.status === 'Active').length,
    inactive: users.filter((u) => u.status === 'Inactive').length,
    admins: users.filter((u) => u.role === 'admin').length,
  }), [users])

  const getRoleColor = (role: string) => {
    switch (role) {
      case 'admin': return 'bg-purple-100 text-purple-800'
      case 'lab_manager': return 'bg-blue-100 text-blue-800'
      case 'pi': return 'bg-indigo-100 text-indigo-800'
      case 'scientist':
      case 'engineer': return 'bg-green-100 text-green-800'
      case 'technician': return 'bg-yellow-100 text-yellow-800'
      case 'viewer': return 'bg-gray-100 text-gray-800'
      default: return 'bg-gray-100 text-gray-800'
    }
  }

  const getStatusColor = (status: UserVM['status']) => {
    switch (status) {
      case 'Active': return 'bg-green-100 text-green-800'
      case 'Inactive': return 'bg-gray-100 text-gray-800'
      default: return 'bg-gray-100 text-gray-800'
    }
  }

  const getStatusIcon = (status: UserVM['status']) => {
    switch (status) {
      case 'Active': return <CheckCircle2 className="w-4 h-4" />
      case 'Inactive': return <XCircle className="w-4 h-4" />
      default: return <Clock className="w-4 h-4" />
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      {/* Header */}
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-blue-500 to-cyan-600 rounded-xl flex items-center justify-center">
            <Users className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Users &amp; Roles</h1>
            <p className="text-gray-600 mt-1">Manage user accounts and permissions</p>
          </div>
        </div>
        <Button onClick={openInvite} data-testid="invite-user-button">
          <UserPlus className="w-4 h-4 mr-2" />
          Invite user
        </Button>
      </div>

      {/* Statistics */}
      <div className="grid grid-cols-4 gap-4 mb-6">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total Users</p>
              <p className="text-2xl font-bold text-gray-900">{stats.total}</p>
            </div>
            <Users className="w-8 h-8 text-gray-400" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Active</p>
              <p className="text-2xl font-bold text-green-600">{stats.active}</p>
            </div>
            <CheckCircle2 className="w-8 h-8 text-green-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Inactive</p>
              <p className="text-2xl font-bold text-gray-600">{stats.inactive}</p>
            </div>
            <XCircle className="w-8 h-8 text-gray-500" />
          </div>
        </Card>
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Administrators</p>
              <p className="text-2xl font-bold text-purple-600">{stats.admins}</p>
            </div>
            <Shield className="w-8 h-8 text-purple-500" />
          </div>
        </Card>
      </div>

      {/* Filters */}
      <div className="bg-white rounded-lg border border-gray-200 p-4 mb-6">
        <div className="grid grid-cols-3 gap-4">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <Input
              placeholder="Search users..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-10"
            />
          </div>
          <Select value={filterRole} onValueChange={setFilterRole}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Roles</SelectItem>
              {roleOptions.map((role) => (
                <SelectItem key={role} value={role}>{titleCase(role)}</SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={filterStatus} onValueChange={setFilterStatus}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Statuses</SelectItem>
              <SelectItem value="Active">Active</SelectItem>
              <SelectItem value="Inactive">Inactive</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>

      {/* Users Grid */}
      <div className="grid grid-cols-1 gap-4">
        {filteredUsers.map((user) => (
          <Card key={user.id} className="p-6 hover:shadow-lg transition-shadow">
            <div className="flex items-start justify-between">
              <div className="flex-1">
                <div className="flex items-center gap-3 mb-3">
                  <h3 className="text-lg font-semibold text-gray-900">
                    {user.name}
                  </h3>
                  <Badge className={getRoleColor(user.role)}>
                    <Shield className="w-3 h-3 mr-1" />
                    {titleCase(user.role)}
                  </Badge>
                  <Badge className={getStatusColor(user.status)}>
                    {getStatusIcon(user.status)}
                    <span className="ml-1">{user.status}</span>
                  </Badge>
                </div>

                <div className="grid grid-cols-4 gap-4 text-sm">
                  <div>
                    <p className="text-gray-600">User ID</p>
                    <p className="font-medium text-gray-900 font-mono text-xs">{user.id}</p>
                  </div>
                  <div>
                    <p className="text-gray-600">Email</p>
                    <p className="font-medium text-gray-900">{user.email}</p>
                  </div>
                  <div>
                    <p className="text-gray-600">Created</p>
                    <p className="font-medium text-gray-900">{user.created}</p>
                  </div>
                  <div>
                    <p className="text-gray-600">Last Login</p>
                    <p className="font-medium text-gray-900">{user.lastLogin}</p>
                  </div>
                </div>
              </div>

              <div className="flex gap-2 ml-4">
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    setSelectedUser(user)
                    setShowDetailsDialog(true)
                  }}
                >
                  <Eye className="w-4 h-4" />
                </Button>
              </div>
            </div>
          </Card>
        ))}
      </div>

      {isLoading && (
        <div className="text-center py-12 text-gray-500">
          <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin" />
          <p className="text-sm">Loading users…</p>
        </div>
      )}

      {isError && !isLoading && (
        <div className="text-center py-12">
          <AlertCircle className="w-16 h-16 text-red-400 mx-auto mb-4 opacity-60" />
          <h3 className="text-lg font-medium text-red-600 mb-2">Could not load users</h3>
          <p className="text-gray-600">{getErrorMessage(error)}</p>
        </div>
      )}

      {!isLoading && !isError && filteredUsers.length === 0 && (
        <div className="text-center py-12">
          <Users className="w-16 h-16 text-gray-300 mx-auto mb-4" />
          <h3 className="text-lg font-medium text-gray-900 mb-2">No users found</h3>
          <p className="text-gray-600">
            {searchQuery || filterRole !== 'all' || filterStatus !== 'all'
              ? 'Try adjusting your search or filters'
              : 'No users in this organization yet'}
          </p>
        </div>
      )}

      {/* Details Dialog */}
      <Dialog open={showDetailsDialog} onOpenChange={setShowDetailsDialog}>
        <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>User Details</DialogTitle>
          </DialogHeader>

          {selectedUser && (
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                <h2 className="text-2xl font-bold text-gray-900">
                  {selectedUser.name}
                </h2>
                <Badge className={getRoleColor(selectedUser.role)}>
                  <Shield className="w-3 h-3 mr-1" />
                  {titleCase(selectedUser.role)}
                </Badge>
                <Badge className={getStatusColor(selectedUser.status)}>
                  {getStatusIcon(selectedUser.status)}
                  <span className="ml-1">{selectedUser.status}</span>
                </Badge>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-3">
                  <div>
                    <Label className="text-gray-600">User ID</Label>
                    <p className="font-medium font-mono text-sm">{selectedUser.id}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Email</Label>
                    <p className="font-medium">{selectedUser.email}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Role</Label>
                    <p className="font-medium">{titleCase(selectedUser.role)}</p>
                  </div>
                </div>

                <div className="space-y-3">
                  <div>
                    <Label className="text-gray-600">Status</Label>
                    <p className="font-medium">{selectedUser.status}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Created</Label>
                    <p className="font-medium">{selectedUser.created}</p>
                  </div>
                  <div>
                    <Label className="text-gray-600">Last Login</Label>
                    <p className="font-medium">{selectedUser.lastLogin}</p>
                  </div>
                </div>
              </div>
            </div>
          )}

          {selectedUser && (
            <div className="border-t pt-4 space-y-3">
              <Label className="text-gray-600">Admin actions</Label>
              {actionError && (
                <div className="rounded-md bg-red-50 p-3 text-sm text-red-800" data-testid="admin-action-error">
                  {actionError}
                </div>
              )}
              <div className="flex items-center gap-3">
                <Select
                  value={selectedUser.role}
                  onValueChange={(role) =>
                    updateMutation.mutate({ id: selectedUser.id, data: { role } })
                  }
                >
                  <SelectTrigger className="w-44" data-testid="role-select">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {['admin', 'pi', 'engineer', 'technician', 'viewer'].map((r) => (
                      <SelectItem key={r} value={r}>{titleCase(r)}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  variant={selectedUser.status === 'Active' ? 'destructive' : 'default'}
                  disabled={updateMutation.isPending}
                  data-testid="toggle-active-button"
                  onClick={() =>
                    updateMutation.mutate({
                      id: selectedUser.id,
                      data: { is_active: selectedUser.status !== 'Active' },
                    })
                  }
                >
                  {selectedUser.status === 'Active' ? 'Deactivate' : 'Reactivate'}
                </Button>
              </div>
              <p className="text-xs text-gray-500">
                Role and status changes apply immediately. You cannot demote or
                deactivate your own account.
              </p>
            </div>
          )}

          <DialogFooter>
            <Button onClick={() => setShowDetailsDialog(false)}>Close</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Invite Dialog (Phase 7b) */}
      <Dialog open={showInviteDialog} onOpenChange={setShowInviteDialog}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>Invite a user</DialogTitle>
          </DialogHeader>
          {inviteSent ? (
            <div className="rounded-md bg-green-50 p-4 text-sm text-green-800" data-testid="invite-sent">
              <Mail className="w-4 h-4 inline mr-1" />
              Invitation created for <strong>{inviteEmail}</strong>. They&apos;ll
              receive a set-password link valid for 7 days.
            </div>
          ) : (
            <div className="space-y-4">
              {actionError && (
                <div className="rounded-md bg-red-50 p-3 text-sm text-red-800">
                  {actionError}
                </div>
              )}
              <div className="space-y-2">
                <Label htmlFor="invite-email">Email</Label>
                <Input
                  id="invite-email"
                  type="email"
                  value={inviteEmail}
                  onChange={(e) => setInviteEmail(e.target.value)}
                  placeholder="person@yourlab.com"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="invite-name">Name</Label>
                <Input
                  id="invite-name"
                  value={inviteName}
                  onChange={(e) => setInviteName(e.target.value)}
                  placeholder="Full name"
                />
              </div>
              <div className="space-y-2">
                <Label>Role</Label>
                <Select value={inviteRole} onValueChange={setInviteRole}>
                  <SelectTrigger data-testid="invite-role-select">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {['admin', 'pi', 'engineer', 'technician', 'viewer'].map((r) => (
                      <SelectItem key={r} value={r}>{titleCase(r)}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}
          <DialogFooter>
            {inviteSent ? (
              <Button onClick={() => setShowInviteDialog(false)}>Done</Button>
            ) : (
              <>
                <Button variant="outline" onClick={() => setShowInviteDialog(false)}>
                  Cancel
                </Button>
                <Button
                  disabled={!inviteEmail || !inviteName || inviteMutation.isPending}
                  onClick={() => inviteMutation.mutate()}
                  data-testid="send-invite-button"
                >
                  {inviteMutation.isPending ? 'Inviting…' : 'Send invite'}
                </Button>
              </>
            )}
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
