"use client";

/**
 * Tool store — Session 7.1.
 *
 * Holds the currently selected tool ID and the recipe last loaded into
 * the workspace, so navigating from /cvd/recipes → /cvd/workspace
 * doesn't lose the selection. Local component useState dropped this on
 * unmount; the store keeps it across navigation.
 *
 * Server state (the full recipe object, the tool's calibration record,
 * etc.) stays in React Query. This store only tracks "what is the user
 * pointing at" — the minimum needed for cross-page continuity.
 */

import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";

interface ToolState {
  /** UUID of the tool currently selected in the workspace. */
  selectedToolId: string | null;
  /** UUID of the recipe last loaded — survives navigation. */
  selectedRecipeId: string | null;
  /** Last process module ('cvd', 'diffusion', 'oxidation', ...) the user visited. */
  lastVisitedModule: string | null;

  setSelectedTool: (toolId: string | null) => void;
  setSelectedRecipe: (recipeId: string | null) => void;
  setLastVisitedModule: (mod: string | null) => void;
  reset: () => void;
}

export const useToolStore = create<ToolState>()(
  persist(
    (set) => ({
      selectedToolId: null,
      selectedRecipeId: null,
      lastVisitedModule: null,

      setSelectedTool: (toolId) => set({ selectedToolId: toolId }),
      setSelectedRecipe: (recipeId) => set({ selectedRecipeId: recipeId }),
      setLastVisitedModule: (mod) => set({ lastVisitedModule: mod }),
      reset: () =>
        set({
          selectedToolId: null,
          selectedRecipeId: null,
          lastVisitedModule: null,
        }),
    }),
    {
      name: "spectra:tool-store",
      // sessionStorage so a fresh tab starts cleanly; localStorage would
      // be a footgun (the user comes back tomorrow to a stale tool
      // selection on a tool that might have been decommissioned).
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? (undefined as unknown as Storage) : window.sessionStorage,
      ),
    },
  ),
);
