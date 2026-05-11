"use client";

/**
 * Notifications store — Session 7.1.
 *
 * In-app notification queue (separate from sonner's transient toasts).
 * Sonner is used for ephemeral toasts; this store holds the *history*
 * the user can review in a notification panel, persisted to
 * sessionStorage so navigating between pages doesn't drop unread items.
 *
 * Why not just sonner: sonner dismisses on a timer and forgets. The
 * build plan calls for notifications that survive navigation. The two
 * systems are complementary — `notify()` here also fires sonner so the
 * user sees the toast immediately AND the notification stays in the
 * queue.
 */

import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";

export type NotificationLevel = "info" | "success" | "warning" | "error";

export interface Notification {
  id: string;
  level: NotificationLevel;
  title: string;
  body?: string;
  createdAt: number;
  read: boolean;
  /** Optional href the user can click to navigate to context. */
  href?: string;
}

interface NotificationsState {
  notifications: Notification[];
  unreadCount: number;

  add: (n: Omit<Notification, "id" | "createdAt" | "read">) => string;
  markRead: (id: string) => void;
  markAllRead: () => void;
  remove: (id: string) => void;
  clear: () => void;
}

const MAX_NOTIFICATIONS = 50;

function newId(): string {
  // Web Crypto is available in all the browsers the app targets. Falls
  // back to Math.random for the SSR pass (where this should never fire
  // because all add() calls come from event handlers).
  if (typeof window !== "undefined" && window.crypto?.randomUUID) {
    return window.crypto.randomUUID();
  }
  return Math.random().toString(36).slice(2);
}

function recomputeUnread(list: Notification[]): number {
  return list.reduce((acc, n) => (n.read ? acc : acc + 1), 0);
}

export const useNotificationsStore = create<NotificationsState>()(
  persist(
    (set) => ({
      notifications: [],
      unreadCount: 0,

      add: (n) => {
        const id = newId();
        const next: Notification = {
          id,
          createdAt: Date.now(),
          read: false,
          ...n,
        };
        set((state) => {
          // Newest first; trim to MAX so an attacker can't OOM
          // sessionStorage by spamming a websocket.
          const notifications = [next, ...state.notifications].slice(0, MAX_NOTIFICATIONS);
          return { notifications, unreadCount: recomputeUnread(notifications) };
        });
        return id;
      },

      markRead: (id) =>
        set((state) => {
          const notifications = state.notifications.map((n) =>
            n.id === id ? { ...n, read: true } : n,
          );
          return { notifications, unreadCount: recomputeUnread(notifications) };
        }),

      markAllRead: () =>
        set((state) => ({
          notifications: state.notifications.map((n) => ({ ...n, read: true })),
          unreadCount: 0,
        })),

      remove: (id) =>
        set((state) => {
          const notifications = state.notifications.filter((n) => n.id !== id);
          return { notifications, unreadCount: recomputeUnread(notifications) };
        }),

      clear: () => set({ notifications: [], unreadCount: 0 }),
    }),
    {
      name: "spectra:notifications",
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? (undefined as unknown as Storage) : window.sessionStorage,
      ),
    },
  ),
);
