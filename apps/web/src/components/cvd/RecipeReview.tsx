"use client";

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cvdApi, type CVDRecipe, type CVDRecipeReview } from "@/lib/api/cvd";

export function ApprovalRecord({ recipe }: { recipe: CVDRecipe }) {
  if (
    recipe.status !== "approved" ||
    !recipe.approved_by_id ||
    !recipe.approval_date
  )
    return null;
  return (
    <details className="mt-1 max-w-xs text-xs [overflow-wrap:anywhere]">
      <summary className="cursor-pointer underline">Review record</summary>
      <div className="mt-2 space-y-1">
        <p>Reviewer · {recipe.approved_by_id}</p>
        <time dateTime={recipe.approval_date}>
          {new Date(recipe.approval_date).toLocaleString()}
        </time>
        {recipe.approval_rationale && (
          <p className="whitespace-pre-wrap">{recipe.approval_rationale}</p>
        )}
        {recipe.approved_revision && (
          <p>
            Simulation revision · <code>{recipe.approved_revision}</code>
          </p>
        )}
      </div>
    </details>
  );
}

function Snapshot({ review }: { review: CVDRecipeReview }) {
  const { recipe: r } = review;
  const mode = r.process_mode;
  const temperature = r.temperature_profile;
  const pressure = r.pressure_setpoints;
  const flows = r.gas_flows;
  return (
    <section
      aria-label="Draft configuration"
      className="space-y-3 text-sm [overflow-wrap:anywhere]"
    >
      <div>
        <h3 className="text-base font-semibold">
          {r.name} · v{r.version}
        </h3>
        <p>
          {mode?.name} · {mode?.pressure_mode} · {mode?.energy_mode} ·{" "}
          {mode?.reactor_type} · {mode?.chemistry_type}
        </p>
        {r.description && (
          <p className="mt-1 whitespace-pre-wrap">{r.description}</p>
        )}
        <p className="mt-1 text-xs text-slate-600">
          Author · {r.created_by_id}
        </p>
      </div>
      <dl className="grid gap-3 rounded-lg border bg-slate-50 p-3 sm:grid-cols-2">
        <div>
          <dt className="font-medium">Film targets</dt>
          <dd>
            {r.film_target} · {r.thickness_target_nm} nm
          </dd>
          <dd>{r.uniformity_target_pct}% uniformity target</dd>
        </div>
        <div>
          <dt className="font-medium">Pressure</dt>
          <dd>
            {pressure.base_pressure_pa} Pa base · {pressure.process_pressure_pa}{" "}
            Pa process
          </dd>
          <dd>{pressure.throttle_valve_position_pct}% throttle position</dd>
        </div>
        <div>
          <dt className="font-medium">Temperature</dt>
          {temperature.zones.map(
            (zone: Record<string, number>, index: number) => (
              <dd key={index}>
                Zone {zone.zone} · {zone.setpoint_c} °C ·{" "}
                {zone.ramp_rate_c_per_min} °C/min
              </dd>
            ),
          )}
          <dd>Soak · {temperature.soak_time_s} s</dd>
        </div>
        <div>
          <dt className="font-medium">Flows</dt>
          {flows.gases.map(
            (gas: Record<string, string | number>, index: number) => (
              <dd key={index}>
                {gas.name} · {gas.flow_sccm} sccm · {gas.mfc_id}
              </dd>
            ),
          )}
          <dd>
            Carrier · {flows.carrier_gas} · {flows.carrier_flow_sccm} sccm
          </dd>
        </div>
        {r.plasma_settings && (
          <div>
            <dt className="font-medium">Plasma</dt>
            <dd>
              {r.plasma_settings.rf_power_w} W ·{" "}
              {r.plasma_settings.frequency_mhz} MHz
            </dd>
            {r.plasma_settings.bias_voltage_v != null && (
              <dd>Bias · {r.plasma_settings.bias_voltage_v} V</dd>
            )}
          </div>
        )}
      </dl>
      <div>
        <h4 className="font-medium">Steps</h4>
        <ol className="list-decimal space-y-1 pl-5">
          {r.recipe_steps.map((step) => (
            <li key={step.step}>
              {step.name} · {step.action} · {step.duration_s} s
            </li>
          ))}
        </ol>
      </div>
      <details>
        <summary className="cursor-pointer underline">
          Full configuration and mode
        </summary>
        <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap rounded bg-slate-100 p-2 text-xs">
          {JSON.stringify(r, null, 2)}
        </pre>
      </details>
      <p className="text-xs text-slate-600">
        Revision · <code>{review.review_revision}</code>
      </p>
    </section>
  );
}

interface Props {
  recipeId: string;
  organizationId: string;
  reviewerId: string;
  onClose: (approved?: CVDRecipe) => void;
}

export default function RecipeReview({
  recipeId,
  organizationId,
  reviewerId,
  onClose,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const pending = useRef(false);
  const [review, setReview] = useState<CVDRecipeReview>();
  const [rationale, setRationale] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const modal = dialog.current;
    modal?.showModal();
    const request = new AbortController();
    // A single fresh read per opening. Refetches of the list must never swap
    // the configuration beneath the reviewer's text and confirmation.
    cvdApi
      .getRecipeReview(recipeId, request.signal)
      .then((snapshot) => {
        if (request.signal.aborted) return;
        const r = snapshot.recipe;
        if (
          r.id !== recipeId ||
          r.org_id !== organizationId ||
          r.status !== "draft" ||
          !r.created_by_id ||
          r.created_by_id === reviewerId ||
          r.process_mode?.org_id !== organizationId ||
          r.process_mode.id !== r.process_mode_id ||
          !/^[a-f0-9]{64}$/.test(snapshot.review_revision) ||
          !Array.isArray(r.temperature_profile?.zones) ||
          !Array.isArray(r.gas_flows?.gases) ||
          !Array.isArray(r.recipe_steps) ||
          !r.pressure_setpoints
        ) {
          throw Error("This draft is unavailable for independent review.");
        }
        setReview(snapshot);
      })
      .catch((err: unknown) => {
        if (!request.signal.aborted)
          setError(
            err instanceof Error ? err.message : "Could not load this review.",
          );
      });
    return () => {
      request.abort();
      modal?.close();
    };
  }, [recipeId, organizationId, reviewerId]);

  const ready =
    !!review && !!rationale.trim() && confirmed && !saving && !error;
  const approve = async () => {
    if (!review || !ready || pending.current) return;
    pending.current = true;
    setSaving(true);
    try {
      const approved = await cvdApi.approveRecipe(recipeId, {
        review_revision: review.review_revision,
        rationale: rationale.trim(),
        confirm_simulation_only: true,
      });
      if (
        approved.id !== recipeId ||
        approved.org_id !== organizationId ||
        approved.status !== "approved" ||
        approved.approved_by_id !== reviewerId ||
        approved.approved_revision !== review.review_revision ||
        !approved.approval_date ||
        !approved.approval_rationale
      ) {
        throw Error("The server response did not match this review.");
      }
      onClose(approved);
    } catch (err) {
      pending.current = false;
      setSaving(false);
      setConfirmed(false);
      const message =
        err instanceof Error ? err.message : "Could not confirm approval.";
      setError(
        message +
          " Close this review and check the current record before trying again.",
      );
    }
  };

  return (
    <dialog
      ref={dialog}
      aria-labelledby="recipe-review-title"
      aria-describedby="recipe-review-scope"
      className="m-auto max-h-[90dvh] w-[calc(100%-2rem)] max-w-2xl space-y-4 overflow-y-auto rounded-xl bg-white p-4 text-slate-900 shadow-xl backdrop:bg-slate-900/60 sm:p-6"
      onCancel={(event) => {
        event.preventDefault();
        if (!pending.current) onClose();
      }}
    >
      <header>
        <h2 className="text-xl font-semibold" id="recipe-review-title">
          Review draft
        </h2>
        <p id="recipe-review-scope" className="mt-1 text-sm text-slate-600">
          Approval locks this draft for simulation only. It starts no run and
          grants no equipment access.
        </p>
      </header>
      {review ? (
        <>
          <Snapshot review={review} />
          <div className="border-t pt-3 text-sm">
            <label className="font-medium" htmlFor="recipe-review-rationale">
              Review rationale
            </label>
            <Textarea
              id="recipe-review-rationale"
              required
              maxLength={2000}
              className="mt-1"
              value={rationale}
              disabled={saving || !!error}
              onChange={(event) => {
                setRationale(event.target.value);
                setConfirmed(false);
              }}
            />
            <p className="text-xs text-slate-600">
              Your identity, decision time and rationale will be recorded.
            </p>
          </div>
          <label className="flex items-start gap-2 text-sm">
            <input
              type="checkbox"
              className="mt-0.5 h-4 w-4 shrink-0"
              checked={confirmed}
              disabled={saving || !!error}
              onChange={(event) => setConfirmed(event.target.checked)}
            />
            I reviewed this revision for simulation only.
          </label>
        </>
      ) : (
        !error && <p role="status">Loading the current draft…</p>
      )}
      {error && (
        <p
          role="alert"
          className="rounded-md bg-red-50 p-3 text-sm text-red-800"
        >
          {error}
        </p>
      )}
      <div className="flex flex-wrap justify-end gap-2">
        <Button variant="outline" disabled={saving} onClick={() => onClose()}>
          {error ? "Close" : "Cancel"}
        </Button>
        {review && (
          <Button onClick={approve} disabled={!ready}>
            {saving ? "Saving review…" : "Approve for simulation"}
          </Button>
        )}
      </div>
    </dialog>
  );
}
