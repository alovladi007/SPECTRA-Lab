"use client";

/**
 * In-flight runs store — Session 7.1.
 *
 * Mirrors the API's "active runs" set as a client-side cache so any
 * page can render the right-rail "currently running" tray without
 * each one rerunning its own polling loop. The source of truth is
 * still the server — this store just denormalizes the bits we care
 * about and exposes update hooks.
 *
 * NOT persisted: the truth is the server. On reload the AppShell
 * refetches and repopulates. Storing this in sessionStorage would
 * cause hours-old "running" entries to ghost-render after a reboot.
 *
 * Updates come from two places:
 *   1. polling/React-Query handlers — call `upsert` whenever a run's
 *      status changes,
 *   2. the WebSocket telemetry stream (services/analysis exposes one
 *      per run) — calls `setProgress` as new frames arrive.
 */

import { create } from "zustand";

export type RunStatus = "queued" | "running" | "paused" | "succeeded" | "failed" | "aborted";

export interface ActiveRun {
  id: string;
  runNumber: string;
  module: "cvd" | "diffusion" | "oxidation" | "implant" | "rtp" | "spc" | string;
  status: RunStatus;
  /** 0..1 — progress fraction reported by the Celery task. */
  progress: number;
  startedAt?: string;
  toolId?: string;
  recipeId?: string;
}

interface RunsState {
  activeRuns: Record<string, ActiveRun>;

  upsert: (run: ActiveRun) => void;
  setProgress: (id: string, progress: number) => void;
  setStatus: (id: string, status: RunStatus) => void;
  remove: (id: string) => void;
  replaceAll: (runs: ActiveRun[]) => void;
  clear: () => void;
}

export const useRunsStore = create<RunsState>((set) => ({
  activeRuns: {},

  upsert: (run) =>
    set((state) => ({
      activeRuns: { ...state.activeRuns, [run.id]: run },
    })),

  setProgress: (id, progress) =>
    set((state) => {
      const existing = state.activeRuns[id];
      if (!existing) return state;
      return {
        activeRuns: {
          ...state.activeRuns,
          [id]: { ...existing, progress: Math.max(0, Math.min(1, progress)) },
        },
      };
    }),

  setStatus: (id, status) =>
    set((state) => {
      const existing = state.activeRuns[id];
      if (!existing) return state;
      return { activeRuns: { ...state.activeRuns, [id]: { ...existing, status } } };
    }),

  remove: (id) =>
    set((state) => {
      const { [id]: _, ...rest } = state.activeRuns;
      return { activeRuns: rest };
    }),

  replaceAll: (runs) =>
    set({
      activeRuns: runs.reduce<Record<string, ActiveRun>>((acc, r) => {
        acc[r.id] = r;
        return acc;
      }, {}),
    }),

  clear: () => set({ activeRuns: {} }),
}));

/** Selector helper: the still-running runs as an array, oldest first. */
export function selectRunningRuns(state: RunsState): ActiveRun[] {
  return Object.values(state.activeRuns)
    .filter((r) => r.status === "running" || r.status === "queued" || r.status === "paused")
    .sort((a, b) => (a.startedAt ?? "").localeCompare(b.startedAt ?? ""));
}
