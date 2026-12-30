"use client";

import React, { useEffect, useRef, useState } from "react";
import { useAuthStore } from "@/stores";
import { getAccessToken } from "@/lib/api-client";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  ChevronLeft,
  ChevronRight,
  Check,
  Loader2,
  AlertCircle,
  CheckCircle,
  Beaker,
  Settings,
  Layers,
  Play,
} from "lucide-react";
import { cvdApi, type CVDRecipe, type CVDToolStatus } from "@/lib/api/cvd";

interface RunConfigurationWizardProps {
  organizationId: string;
  onRunCreated?: (runIds: string[]) => void;
  onCancel?: () => void;
  onSubmittingChange?: (pending: boolean) => void;
}

interface WaferEntry {
  id: string;
  slotNumber: number;
}

function canSelect(status: CVDToolStatus | undefined, toolId: string) {
  return (
    !!toolId &&
    status?.tool_id === toolId &&
    status.instrument_status === "online" &&
    status.state === "IDLE" &&
    status.current_run_id === null
  );
}

// Both CVD launch dialogs use the same final checks. A genuinely new session
// or changed approval requires a new review, even if this tab still has old data.
export function useLaunchSession(organizationId: string) {
  const userId = useAuthStore((s) => s.user?.id);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  return () => {
    const { user, tokens, isAuthenticated } = useAuthStore.getState();
    return (
      mounted.current &&
      isAuthenticated &&
      !!user &&
      user.id === userId &&
      user.organization_id === organizationId &&
      ["admin", "pi", "engineer"].includes(user.role) &&
      !!tokens?.access_token &&
      tokens.access_token === getAccessToken()
    );
  };
}

export async function recheckSelection(
  recipe: CVDRecipe,
  toolId: string,
  organizationId: string,
  current: () => boolean,
) {
  if (!current()) throw Error("Your session changed. Reopen this form.");
  const fresh = await cvdApi.getRecipe(recipe.id).catch(() => undefined);
  if (!current()) throw Error("Your session changed. Reopen this form.");
  if (
    !fresh ||
    fresh.id !== recipe.id ||
    fresh.org_id !== organizationId ||
    fresh.status !== "approved" ||
    fresh.version !== recipe.version ||
    fresh.process_mode_id !== recipe.process_mode_id ||
    fresh.updated_at !== recipe.updated_at
  ) {
    return "recipe";
  }
  const status = await cvdApi.getToolStatus(toolId).catch(() => undefined);
  if (!current()) throw Error("Your session changed. Reopen this form.");
  return canSelect(status, toolId) ? null : "tool";
}

const WIZARD_STEPS = [
  { id: 1, title: "Select Recipe", icon: Beaker },
  { id: 2, title: "Select Tool", icon: Settings },
  { id: 3, title: "Configure Wafers", icon: Layers },
  { id: 4, title: "Review & Launch", icon: Play },
];

export default function RunConfigurationWizard({
  organizationId,
  onRunCreated,
  onCancel,
  onSubmittingChange,
}: RunConfigurationWizardProps) {
  const current = useLaunchSession(organizationId);
  const userId = useAuthStore((s) => s.user?.id);
  const pending = useRef(false);
  const [currentStep, setCurrentStep] = useState(1);
  const [error, setError] = useState<string | null>(null);

  // Step 1: Recipe Selection
  const [selectedRecipe, setSelectedRecipe] = useState<CVDRecipe | null>(null);
  const [recipeFilter, setRecipeFilter] = useState("");

  // Step 2: Tool Selection
  const [selectedToolId, setSelectedToolId] = useState<string>("");

  // Step 3: Wafer Configuration
  const [lotId, setLotId] = useState("");
  const [wafers, setWafers] = useState<WaferEntry[]>([
    { id: "", slotNumber: 1 },
  ]);

  const [isSubmitting, setIsSubmitting] = useState(false);

  const recipeQuery = useInfiniteQuery({
    queryKey: ["cvd", organizationId, "approved-recipes", userId],
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      cvdApi.getRecipes({ is_active: true, skip: pageParam, limit: 101 }),
    getNextPageParam: (rows, _pages, skip) =>
      rows.length > 100 ? skip + 100 : undefined,
    enabled: !!organizationId,
    retry: false,
  });
  const recipes = recipeQuery.isError
    ? []
    : (
        recipeQuery.data?.pages.flatMap((rows) => rows.slice(0, 100)) ?? []
      ).filter((r) => r.status === "approved" && r.org_id === organizationId);
  const isLoading = recipeQuery.isLoading;

  const inventory = useQuery({
    queryKey: ["cvd", organizationId, "inventory", userId, selectedRecipe?.id],
    enabled: !!organizationId && !!selectedRecipe && currentStep >= 2,
    retry: 1,
    refetchInterval: 15000,
    queryFn: async () => {
      const tools = await cvdApi.getInstruments();
      return Promise.all(
        tools.map(async (tool) => {
          if (tool.status !== "online") return { ...tool, check: undefined };
          const check = await cvdApi
            .getToolStatus(tool.id)
            .catch(() => undefined);
          return { ...tool, check };
        }),
      );
    },
  });
  const tools = inventory.isError ? [] : (inventory.data ?? []);
  const selected = tools.find((t) => t.id === selectedToolId);

  const filteredRecipes = recipes.filter((recipe) => {
    if (!recipeFilter) return true;
    return (
      recipe.name.toLowerCase().includes(recipeFilter.toLowerCase()) ||
      recipe.description?.toLowerCase().includes(recipeFilter.toLowerCase()) ||
      recipe.tags?.some((tag) =>
        tag.toLowerCase().includes(recipeFilter.toLowerCase()),
      )
    );
  });

  const addWafer = () => {
    const nextSlot = wafers.length + 1;
    setWafers([...wafers, { id: "", slotNumber: nextSlot }]);
  };

  const removeWafer = (index: number) => {
    const updated = wafers.filter((_, i) => i !== index);
    // Re-number slots
    updated.forEach((wafer, i) => {
      wafer.slotNumber = i + 1;
    });
    setWafers(updated);
  };

  const updateWaferId = (index: number, id: string) => {
    const updated = [...wafers];
    updated[index].id = id;
    setWafers(updated);
  };

  const canProceedToStep2 = () => {
    return (
      !!selectedRecipe &&
      recipes.some(
        (r) => r.id === selectedRecipe.id && r.org_id === organizationId,
      )
    );
  };

  const canProceedToStep3 = () => {
    return canProceedToStep2() && canSelect(selected?.check, selectedToolId);
  };

  const canProceedToStep4 = () => {
    return (
      canProceedToStep3() &&
      lotId.trim() !== "" &&
      lotId.trim().length <= 100 &&
      wafers.length <= 25 &&
      new Set(wafers.map((w) => w.id.trim())).size === wafers.length &&
      wafers.length > 0 &&
      wafers.every((w) => w.id.trim() !== "")
    );
  };

  const canSubmit = () => {
    return canProceedToStep4() && !inventory.isFetching && !isSubmitting;
  };

  const handleNext = () => {
    setError(null);
    if (currentStep < WIZARD_STEPS.length) {
      setCurrentStep(currentStep + 1);
    }
  };

  const handlePrevious = () => {
    setError(null);
    if (currentStep > 1) {
      setCurrentStep(currentStep - 1);
    }
  };

  const handleSubmit = async () => {
    if (!selectedRecipe || !canSubmit() || pending.current) return;
    pending.current = true;
    onSubmittingChange?.(true);

    setIsSubmitting(true);
    setError(null);

    try {
      const changed = await recheckSelection(
        selectedRecipe,
        selectedToolId,
        organizationId,
        current,
      );
      if (!current()) throw Error("Your session changed. Reopen this form.");
      if (changed === "recipe") {
        setSelectedRecipe(null);
        setSelectedToolId("");
        setCurrentStep(1);
        setError(
          "Could not confirm the approved recipe version. Review the recipe again.",
        );
        void recipeQuery.refetch();
        return;
      }
      if (changed === "tool") {
        setSelectedToolId("");
        setCurrentStep(2);
        setError(
          "Could not confirm an idle instrument. Check its status again.",
        );
        void inventory.refetch();
        return;
      }
      const waferIds = wafers.map((w) => w.id.trim());

      const response = await cvdApi.createBatchRuns({
        cvd_recipe_id: selectedRecipe.id,
        process_mode_id: selectedRecipe.process_mode_id,
        instrument_id: selectedToolId,
        org_id: organizationId,
        lot_id: lotId.trim(),
        wafer_ids: waferIds,
      });

      if (current() && onRunCreated) {
        onRunCreated(response.run_ids);
      }
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not submit the runs. Check run history before trying again.",
      );
    } finally {
      pending.current = false;
      onSubmittingChange?.(false);
      setIsSubmitting(false);
    }
  };

  const renderStep1 = () => (
    <div className="space-y-4">
      <div>
        <Label htmlFor="recipe-filter">Search Recipes</Label>
        <Input
          id="recipe-filter"
          placeholder="Filter loaded recipes by name, description or tags"
          value={recipeFilter}
          onChange={(e) => setRecipeFilter(e.target.value)}
        />
      </div>

      <div className="space-y-2 max-h-96 overflow-y-auto">
        {isLoading ? (
          <div className="flex items-center justify-center py-8">
            <Loader2 className="h-6 w-6 animate-spin" />
          </div>
        ) : filteredRecipes.length === 0 ? (
          <Alert>
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>
              {recipeQuery.isError
                ? "Approved recipes are unavailable."
                : "No matching approved recipes among those loaded."}
            </AlertDescription>
          </Alert>
        ) : (
          filteredRecipes.map((recipe) => (
            <Card
              key={recipe.id}
              role="button"
              tabIndex={0}
              aria-pressed={selectedRecipe?.id === recipe.id}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  event.currentTarget.click();
                }
              }}
              className={`cursor-pointer transition-colors ${
                selectedRecipe?.id === recipe.id
                  ? "border-blue-500 bg-blue-50"
                  : "hover:bg-gray-50"
              }`}
              onClick={() => {
                setSelectedRecipe(recipe);
                setSelectedToolId("");
              }}
            >
              <CardHeader className="p-4">
                <div className="flex items-start justify-between">
                  <div className="flex-1">
                    <CardTitle className="text-base">{recipe.name}</CardTitle>
                    {recipe.description && (
                      <CardDescription className="text-sm mt-1">
                        {recipe.description}
                      </CardDescription>
                    )}
                  </div>
                  {selectedRecipe?.id === recipe.id && (
                    <CheckCircle className="h-5 w-5 text-blue-500 flex-shrink-0 ml-2" />
                  )}
                </div>
                <div className="flex flex-wrap gap-1 mt-2">
                  {recipe.tags?.map((tag) => (
                    <Badge key={tag} variant="secondary" className="text-xs">
                      {tag}
                    </Badge>
                  ))}
                </div>
                <div className="flex flex-wrap gap-3 mt-2 text-xs text-muted-foreground">
                  <span>Film {recipe.film_target}</span>
                  <span>Version {recipe.version}</span>
                  <span>Target {recipe.thickness_target_nm} nm</span>
                  {recipe.uniformity_target_pct != null && (
                    <span>Uniformity {recipe.uniformity_target_pct}%</span>
                  )}
                </div>
              </CardHeader>
            </Card>
          ))
        )}
      </div>
      {recipeQuery.isError ? (
        <Button
          type="button"
          variant="outline"
          onClick={() => void recipeQuery.refetch()}
        >
          Retry recipes
        </Button>
      ) : (
        recipeQuery.hasNextPage && (
          <Button
            type="button"
            variant="outline"
            disabled={recipeQuery.isFetching}
            onClick={() => void recipeQuery.fetchNextPage()}
          >
            Load more approved recipes
          </Button>
        )
      )}
    </div>
  );

  const renderStep2 = () => (
    <div className="space-y-4">
      <Alert>
        <AlertCircle className="h-4 w-4" />
        <AlertDescription>
          These are registered instruments. Idle means no active CVD run in the
          database. Confirm recipe compatibility and physical readiness
          separately.
        </AlertDescription>
      </Alert>
      <Button
        variant="outline"
        type="button"
        disabled={inventory.isFetching}
        onClick={() => void inventory.refetch()}
      >
        Refresh status
      </Button>
      <div className="space-y-2">
        {tools.map((tool) => {
          const isAvailable = canSelect(tool.check, tool.id);
          return (
            <button
              type="button"
              key={tool.id}
              disabled={!isAvailable}
              aria-pressed={isAvailable && selectedToolId === tool.id}
              className="w-full rounded-lg border p-4 text-left disabled:opacity-70 aria-pressed:border-primary flex items-center justify-between gap-2"
              onClick={() => setSelectedToolId(tool.id)}
            >
              <span>
                <strong>{tool.name}</strong>
                <br />
                <span className="text-xs text-muted-foreground">
                  {[tool.vendor, tool.model, tool.id]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
              </span>
              <span>
                {tool.status === "online"
                  ? tool.check?.state || "UNAVAILABLE"
                  : tool.status?.toUpperCase() || "UNKNOWN"}
              </span>
            </button>
          );
        })}
      </div>
      {inventory.isLoading ? (
        <p role="status">Checking registered instruments…</p>
      ) : inventory.isError ? (
        <p role="alert">Instrument registry unavailable.</p>
      ) : (
        !tools.some((t) => canSelect(t.check, t.id)) && (
          <p>No registered instrument has a confirmed idle status.</p>
        )
      )}
    </div>
  );

  const renderStep3 = () => (
    <div className="space-y-4">
      <div>
        <Label htmlFor="lot-id">Lot ID *</Label>
        <Input
          id="lot-id"
          maxLength={100}
          placeholder="Enter lot identifier (e.g., LOT-2024-001)"
          value={lotId}
          onChange={(e) => setLotId(e.target.value)}
          required
        />
      </div>

      <p>
        Use up to 25 distinct wafer IDs. Your signed-in account will be recorded
        as the operator.
      </p>

      <div className="border-t pt-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-sm font-medium">Wafer IDs *</span>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={wafers.length >= 25}
            onClick={addWafer}
          >
            Add Wafer
          </Button>
        </div>

        <div className="space-y-2 max-h-64 overflow-y-auto">
          {wafers.map((wafer, index) => (
            <div key={index} className="flex items-center gap-2">
              <div className="w-16">
                <Input
                  aria-label="Slot"
                  value={`Slot ${wafer.slotNumber}`}
                  disabled
                  className="text-xs text-center"
                />
              </div>
              <div className="flex-1">
                <Input
                  aria-label={"Wafer ID for slot " + wafer.slotNumber}
                  placeholder={`Wafer ID (e.g., W${(index + 1)
                    .toString()
                    .padStart(3, "0")})`}
                  value={wafer.id}
                  onChange={(e) => updateWaferId(index, e.target.value)}
                  required
                />
              </div>
              {wafers.length > 1 && (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => removeWafer(index)}
                >
                  Remove
                </Button>
              )}
            </div>
          ))}
        </div>

        {wafers.length === 0 && (
          <Alert>
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>At least one wafer is required.</AlertDescription>
          </Alert>
        )}
      </div>
    </div>
  );

  const renderStep4 = () => (
    <div className="space-y-4">
      <Alert>
        <CheckCircle className="h-4 w-4" />
        <AlertDescription>
          Review your configuration before launching the run.
        </AlertDescription>
      </Alert>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Recipe</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          <div>
            <strong>Name:</strong> {selectedRecipe?.name}
          </div>
          {selectedRecipe?.description && (
            <div>
              <strong>Description:</strong> {selectedRecipe.description}
            </div>
          )}
          <div>
            <strong>Film target</strong> {selectedRecipe?.film_target} ·{" "}
            {selectedRecipe?.thickness_target_nm} nm
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Tool</CardTitle>
        </CardHeader>
        <CardContent>
          <div>
            <strong>Tool:</strong>{" "}
            {tools.find((t) => t.id === selectedToolId)?.name}
          </div>
          <div>
            <strong>Status:</strong>{" "}
            <Badge variant="outline">
              {selected?.check?.state || "UNAVAILABLE"}
            </Badge>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Wafer Configuration</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          <div>
            <strong>Lot ID:</strong> {lotId}
          </div>
          <div>
            <strong>Wafer Count:</strong> {wafers.length}
          </div>
          <div className="mt-2">
            <strong>Wafer IDs:</strong>
            <div className="flex flex-wrap gap-1 mt-1">
              {wafers.map((wafer) => (
                <Badge key={wafer.id} variant="secondary">
                  {wafer.id}
                </Badge>
              ))}
            </div>
          </div>
        </CardContent>
      </Card>

      <Alert variant="default" className="bg-blue-50">
        <AlertCircle className="h-4 w-4" />
        <AlertDescription>
          This will create {wafers.length} run{wafers.length > 1 ? "s" : ""} for
          lot {lotId}.
        </AlertDescription>
      </Alert>
    </div>
  );

  return (
    <Card className="w-full max-w-4xl mx-auto">
      <CardHeader>
        <CardTitle>Run Configuration Wizard</CardTitle>
        <CardDescription>
          Configure and launch CVD runs in {WIZARD_STEPS.length} easy steps
        </CardDescription>
      </CardHeader>

      <CardContent>
        {/* Progress Indicator */}
        <div className="mb-6">
          <div className="flex items-center justify-between gap-1 overflow-x-auto">
            {WIZARD_STEPS.map((step, index) => {
              const Icon = step.icon;
              const isCompleted = currentStep > step.id;
              const isCurrent = currentStep === step.id;

              return (
                <React.Fragment key={step.id}>
                  <div className="flex flex-col items-center">
                    <div
                      className={`w-10 h-10 rounded-full flex items-center justify-center ${
                        isCompleted
                          ? "bg-green-500 text-white"
                          : isCurrent
                            ? "bg-blue-500 text-white"
                            : "bg-gray-200 text-gray-500"
                      }`}
                    >
                      {isCompleted ? (
                        <Check className="h-5 w-5" />
                      ) : (
                        <Icon className="h-5 w-5" />
                      )}
                    </div>
                    <div className="text-xs mt-1 text-center max-w-20">
                      {step.title}
                    </div>
                  </div>
                  {index < WIZARD_STEPS.length - 1 && (
                    <div
                      className={`flex-1 h-0.5 mx-2 ${
                        isCompleted ? "bg-green-500" : "bg-gray-200"
                      }`}
                    />
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </div>

        {/* Error Display */}
        {error && (
          <Alert variant="destructive" className="mb-4">
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {currentStep > 2 && !canProceedToStep3() && (
          <p role="alert">
            Status changed or is unavailable. Return to tool selection to check
            again.
          </p>
        )}
        {/* Step Content */}
        <div className="min-h-[400px]">
          {currentStep === 1 && renderStep1()}
          {currentStep === 2 && renderStep2()}
          {currentStep === 3 && renderStep3()}
          {currentStep === 4 && renderStep4()}
        </div>
      </CardContent>

      <CardFooter className="flex justify-between">
        <Button
          variant="outline"
          onClick={currentStep === 1 ? onCancel : handlePrevious}
          disabled={isSubmitting}
        >
          <ChevronLeft className="h-4 w-4 mr-1" />
          {currentStep === 1 ? "Cancel" : "Previous"}
        </Button>

        {currentStep < WIZARD_STEPS.length ? (
          <Button
            onClick={handleNext}
            disabled={
              (currentStep === 1 && !canProceedToStep2()) ||
              (currentStep === 2 && !canProceedToStep3()) ||
              (currentStep === 3 && !canProceedToStep4())
            }
          >
            Next
            <ChevronRight className="h-4 w-4 ml-1" />
          </Button>
        ) : (
          <Button
            onClick={handleSubmit}
            disabled={!canSubmit() || isSubmitting}
          >
            {isSubmitting ? (
              <>
                <Loader2 className="h-4 w-4 mr-1 animate-spin" />
                Launching...
              </>
            ) : (
              <>
                <Play className="h-4 w-4 mr-1" />
                Launch Runs
              </>
            )}
          </Button>
        )}
      </CardFooter>
    </Card>
  );
}
