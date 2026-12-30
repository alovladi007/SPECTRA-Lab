# CVD records and statistical process control

The CVD workflow on `research/polymorph-atlas` is for simulation and record
review. A registered instrument, a reviewed simulation recipe and an idle
status are separate checks. None of them authorizes physical equipment use.

## Review a recipe

1. In **CVD → Recipes**, an engineer creates a draft or copies an existing
   recipe. Enter explicit targets and a sequence of numbered steps. Updates
   preserve the fields left unchanged. A draft stays outside the launch list.
2. A different PI or administrator opens **Review draft**. The service checks
   the authenticated organization, the author's identity, recorded editors,
   the recipe and its associated mode. The revision identifies the exact
   snapshot and reviewer.
3. Record a rationale and confirm the scope before choosing **Approve for
   simulation**. The server locks and compares the current snapshot. If the
   draft changed, reopen the review. A successful review stores the reviewer,
   time and revision with an audit entry. An approval request does not queue
   a task or create a run.
4. A new revision needs its own review. Historical approvals may predate
   the review metadata. Reconcile these separately before relying on them.

## Follow a saved result

Use **CVD → Runs** to expand a run or open its recorded telemetry. Review
the units, value and source together. A displayed zero is an observation.
A dash means the value is absent. **Submitted** identifies the source of a
record. It does not establish instrument calibration, sample identity or
measurement accuracy.

The overview uses the latest 100 runs in the authenticated organization.
Use one source, recipe and film at a time when examining trends. Check the
instrument filter before attributing a shift to the process. The application
retains the result identifier and the authenticated submitter in provenance.
It rejects duplicate submissions, empty observations, attempts to label a
submission as simulated and writes to the result slot of an unfinished run.

The HTTP telemetry history is the read path for browser review. A separate
optional WebSocket replays stored observations in timestamp and row ID order,
in pages of 256. It rechecks authentication and run ownership on each read.
It closes when it reaches the end of a completed run. Use a WebSocket-capable
ingress for `/api/v1/cvd/ws/telemetry/` or set `NEXT_PUBLIC_ANALYSIS_WS_URL` to
the analysis service's trusted WebSocket base including `/api/v1`. The Next
HTTP route itself cannot upgrade a socket. Keep credentials out of URLs and
proxy logs. Late inserts earlier than the current cursor require a fresh read.

## Interpret the control charts

| View | Data used | Interpretation |
| --- | --- | --- |
| CVD SPC | CVD series, stored control limits, run associations and recorded flags | A recipe filter includes points linked to that recipe. A missing limit stays missing. |
| Dashboard and manufacturing SPC | Organization-wide analysis series and a selected date window | Check the window and record count before comparing summaries. |
| Process control | Paginated point history and alert records from the process-control service | Sample spread and capability estimates use only finite readings in the displayed window. An unevaluated point is distinct from a checked point with no violation. |

The process-control API rejects nonfinite inputs and unordered limits.
It checks Rule 1 from the first observation on individual I-MR series
with subgroup size one and a valid pair of control limits. Other chart
types can record raw observations, but the API rejects new individual
control limits on those charts. It skips automatic checks on incompatible
historical series. Pp and Ppk describe the displayed sample using its
overall deviation and both specification limits. They depend on pagination
and do not establish long-term stability.
Append operations on the same series take a row lock before reading the
previous value. Alert counters advance after the transaction commits.
Acknowledgement records the actor and time. It does not delete an alert or
establish that a process problem has been corrected.

## Simulation queue boundaries

Run submission commits its records before publishing. One batch is a single
ordered task. The worker claims only a queued record in the expected
organization, rechecks the instrument and recipe, and refreshes the run
under lock before saving a result. Simulation instances are isolated.
A duplicate delivery cannot restart a completed run.

A lost broker response can leave an unconfirmed delivery. Check the returned
run IDs and queue state before considering a retry. A terminated worker can
leave a running claim. Reconcile it against the queue and saved records.
Legacy messages without an organization require review. Legacy virtual
metrology, automatic SPC and run-to-run tasks return a disabled status.
Their former placeholder predictions must not drive a process decision.

## Reproduce the checks

Use a non-root local account with the analysis, LIMS, process-control,
research and web dependencies installed. Build the standalone web bundle
in `apps/web` first. The test runner needs PostgreSQL binaries, Redis,
Chromium, Playwright and the verified Alexandria database.

```sh
(cd apps/web && npm ci && npm run build)
python -m research.tests.check_cvd_claims
python -m research.tests.check_cvd_broker --redis /path/to/redis-server
python -m research.tests.verify_application \
  --browser /path/to/chromium --redis /path/to/redis-server \
  --db data-local/pbe/alexandria.sqlite --parallel-migrations
```

Set `SPECTRA_TEST_PG_BIN` if the PostgreSQL tools are outside PATH. The
runner creates temporary services on loopback, migrates as a database owner,
and runs the APIs as the restricted application role. It exercises the review
against disposable records, then inserts a finished test fixture solely to
verify result, telemetry and chart handling. It never starts a worker, calls
a run-creation endpoint or uses a physical instrument. The separate claim
test opens multiple database sessions and exercises only their transactions.

The broker test uses a separate temporary PostgreSQL database, a
password-protected Redis server on loopback and a real Celery worker.
It replaces the simulator class with a deterministic test double. It
checks the production task route, one stored result, 11 telemetry points,
one completion notification, duplicate delivery and an independent
organization. These values exercise software behavior only.

Production broker failover, hard-kill recovery, operator acceptance, physical metrology,
equipment interlocks and production cluster behavior require separate
qualification.
