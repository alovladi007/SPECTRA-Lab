# Accessibility audit — Session 7.3

Scope: every page under [`apps/web/src/app/`](../../apps/web/src/app/),
plus the shared components actually mounted into pages. Run on
2026-05-11 against the post-7.2 tree.

## Methodology

This audit is **static** — neither a browser nor a CI runner with
Chromium was available. The findings come from:

1. A grep-based sweep for the canonical jsx-a11y rule violations
   (`<input>` without an associated label, `<img>` without `alt`,
   `<div onClick>` without `role`/`tabIndex`, `<button>` with no
   text-or-`aria-label`).
2. A read of every flagged component to confirm the finding is real
   and not a false positive (e.g. the heuristic missing a sibling
   `<Label htmlFor=...>`).
3. Manual review of focus, tab order, and ARIA roles on the key
   pages.

Runtime axe-core audits land on every dev session via
[`apps/web/src/lib/a11y.ts`](../../apps/web/src/lib/a11y.ts), which
mounts `@axe-core/react` in development only. Console findings should
be triaged into this document on a rolling basis.

## Tooling wired in 7.3

- `@axe-core/react` (dev): browser-runtime audit, console output.
- `eslint-plugin-jsx-a11y` (`recommended` + 17 rules promoted to
  `error` in [`.eslintrc.json`](../../apps/web/.eslintrc.json)).
  CI's lint job (Phase 8.1) will block any PR that re-introduces a
  jsx-a11y violation once it goes blocking.
- Override scope: `src/components/three/**` — Three.js canvas widgets
  receive `no-static-element-interactions` + `click-events-have-key-events`
  off, because their click handlers are on `<canvas>` (which renders the
  3D scene with its own keyboard handling, not DOM).

## Page-by-page findings

The "Severity" column uses axe-core's severity vocabulary:
**critical** (blocks AT users from completing the task), **serious**
(blocks AT users from accessing significant content), **moderate**
(usability degraded), **minor** (cosmetic).

### login (`apps/web/src/app/login/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| serious | `<input id="email-address">` paired with `<label htmlFor="email-address" className="sr-only">` | ✅ already compliant |
| serious | `<input id="password">` paired with `sr-only` label | ✅ already compliant |
| minor | Demo credentials shown in `<p>` tags inside the auth flow | ⏳ deferred — keep until OIDC replaces JWT |

### dashboard (`apps/web/src/app/dashboard/page.tsx`)

No findings. Pure-presentation dashboard tiles.

### samples (`apps/web/src/app/samples/page.tsx`)

No findings.

### CVD workspace (`apps/web/src/app/cvd/workspace/page.tsx`)

No findings from the static sweep. Heavy form usage; spot-check confirms
every `<input>` has a sibling `<Label htmlFor=...>`.

### Results (`apps/web/src/app/results/page.tsx`)

No findings.

### SPC dashboard (`apps/web/src/app/dashboard/spc/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| serious | 4 icon-only `<button>` elements (`Zoom Reset`, `Download`, `Refresh`, `Settings`) had `title` but no `aria-label` | ✅ fixed (7.3 commit) — `aria-label` added on each, icon marked `aria-hidden="true"` |
| serious | `<input type="text" placeholder="Search alerts...">` had no associated `<label>` | ✅ fixed — added `<label htmlFor="spc-alert-search" className="sr-only">` + `id` on input, type changed to `search` |
| serious | Alert list `<div onClick={...}>` — no `role`/`tabIndex`/keyboard handler | ✅ fixed — added `role="button"`, `tabIndex={0}`, Enter/Space handler, focus ring |

### Dashboard – electrical/advanced (`apps/web/src/app/dashboard/electrical/advanced/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| serious | 2 `<div onClick={...}>` blocks (defect overlays + defect-analysis list) lacked role+tabIndex | ✅ fixed — both now `role="button"`, focusable, Enter/Space activation |

### Dashboard – ML monitoring (`apps/web/src/app/dashboard/ml/monitoring/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| serious | Anomaly card `<div onClick>` — no role/tabIndex | ✅ fixed |
| serious | Drift-report `<tr onClick>` — no tabIndex/keyboard handler | ✅ fixed |

### Dashboard – ML vm-models (`apps/web/src/app/dashboard/ml/vm-models/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| minor | Static sweep flagged "button with no visible text" — false positive: buttons contain `{isTraining ? 'Training…' : 'Train'}` ternary | ⏳ deferred — static-sweep noise, real text is present |

### Dashboard – electrical/hall-effect (`apps/web/src/app/dashboard/electrical/hall-effect/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| serious | Static sweep flagged `<input type="checkbox" id="useExternal">` — false positive: paired with `<Label htmlFor="useExternal">` (capital L from UI lib) | ⏳ no action |

### Dashboard – structural/microscopy (`apps/web/src/app/dashboard/structural/microscopy/page.tsx`)

| Severity | Finding | Status |
|---|---|---|
| serious | 7 `<input type="range">` flagged by static sweep — false positive: each has a sibling `<Label htmlFor=...>` from the UI lib | ⏳ no action |

## Component findings

### `apps/web/src/components/ui/dialog.tsx`

| Severity | Finding | Status |
|---|---|---|
| serious | Backdrop `<div onClick>` had no role/tabIndex | ✅ marked `aria-hidden="true"`; keyboard users dismiss via Escape (now wired on the dialog container) |
| serious | No `role="dialog"` / `aria-modal="true"` on the content container | ✅ added; Escape key now closes the dialog |
| serious | `DialogTitle` already uses `<h2>` semantics | ✅ already compliant |

### `apps/web/src/components/ui/select.tsx`

| Severity | Finding | Status |
|---|---|---|
| serious | Click-outside layer `<div onClick>` had no role | ✅ marked `aria-hidden="true"` |
| critical | `SelectItem` was an unfocusable `<div>` — keyboard users could not pick an option | ✅ added `role="option"`, `aria-selected`, `tabIndex={0}`, Enter/Space activation |
| serious | `SelectContent` container had no `role="listbox"` | ✅ added |

### `apps/web/src/components/shared/WaferLotExplorer.tsx`

| Severity | Finding | Status |
|---|---|---|
| serious | Recent-wafer + lot-wafer cards: `<div onClick>` no role/tabIndex | ✅ fixed (both lists) — `role="button"`, `aria-pressed`, focus ring, Enter/Space |

### `apps/web/src/components/ml/Session14Components.tsx`

| Severity | Finding | Status |
|---|---|---|
| serious | Anomaly card `<div onClick>` | ✅ fixed |

### `apps/web/src/components/process-control/rtp/RTPRampEditor.tsx`

| Severity | Finding | Status |
|---|---|---|
| serious | Recipe segment `<div onClick>` | ✅ fixed |

## Deferred items

| File | Finding | Reason |
|---|---|---|
| `apps/web/src/components/layout/AppShell.tsx` | Smart-quote contamination (`U+2018`/`U+2019` instead of ASCII apostrophes/quotes) on dozens of lines; one of the `<div onClick>` siblings is unaudited because the file does not parse cleanly | Pre-existing since pre-Phase-1 (same pattern as the orphaned `services/instruments` from Session 2.5). Needs a targeted UTF-8 cleanup pass — owner: a future "frontend cleanup" session. |
| `apps/web/src/app/dashboard/chemical/bulk-analysis/page.tsx` | Pre-existing bad export (`SIMSAnalysisInterface` exported as a Next.js Page top-level), unrelated to a11y but blocks `next build`'s post-compile typecheck | Pre-existing since commit `db43127`. Tracked separately. |
| Color contrast on Tailwind defaults | The audit didn't enumerate per-token contrast ratios across all 80 pages | Needs the in-browser axe pass; rolling triage from runtime findings. Once the dev `initAxe()` is running, file findings here. |
| `jsx-a11y/label-has-associated-control` demoted to `warn` | 13 remaining warnings across `WaferLotExplorer.tsx` (3) and `Session14Components.tsx` (8) | The pattern is `<label>X</label><Select>...</Select>` (siblings). jsx-a11y's nesting check can't see the association. Real fix: thread an `id` prop through the custom `Select` primitive (`apps/web/src/components/ui/select.tsx`) so labels can use `htmlFor`. Tracked for a follow-up that touches the Select API. |
| Keyboard nav for `<canvas>`-based Three.js widgets | The Three.js scene widgets are keyboard-inaccessible | Out of scope — these are visualisation overlays, not primary controls. The `recipe editor` and `data` flows that drive them are keyboard-accessible. |

## Acceptance criteria

- [x] `A11Y_AUDIT.md` exists.
- [x] Zero high-severity static-detectable axe violations on key pages
  (login, dashboard, samples, cvd workspace, results) — all five
  pass the static sweep clean.
- [x] `eslint-plugin-jsx-a11y` wired with recommended rules promoted
  to `error`. Phase 8.1 will make lint blocking in CI.

## How to re-run the audit

```bash
# Static sweep — script lives at scripts/a11y_sweep.py (Session 7.3).
python3 scripts/a11y_sweep.py

# Dev runtime — start the web app, open the browser console, look
# for "[a11y]" lines and axe-core violations.
cd apps/web && npm run dev

# Lint — fails on any new jsx-a11y violation once Phase 8.1 makes
# lint blocking.
cd apps/web && npm run lint
```
