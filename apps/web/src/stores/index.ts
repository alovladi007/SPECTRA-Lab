// Barrel — Session 7.1 stores.
//
// Prefer slice selectors:
//   const isAuthenticated = useAuthStore((s) => s.isAuthenticated);
// over the flat-object useAuth() shim — the shim subscribes to the
// whole store and is kept around only for the AuthContext migration.

export { useAuthStore, useAuth, type User } from "./useAuthStore";
export { useToolStore } from "./useToolStore";
export {
  useNotificationsStore,
  type Notification,
  type NotificationLevel,
} from "./useNotificationsStore";
export { useRunsStore, selectRunningRuns, type ActiveRun, type RunStatus } from "./useRunsStore";
