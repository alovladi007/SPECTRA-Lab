# SPECTRA-Lab platform review

**30 December 2026 · research/polymorph-atlas**

Use this branch for a controlled software review. Keep physical equipment
disconnected and use disposable data for the integration checks. The
historical release images predate this work. Deployment requires a fresh
build from this branch.

## Where to start

Open **Dashboard → Research studio** after sign-in. From the research area
menu, choose **Materials search**. Compare GaAs across sources, open an
available structure and inspect the source calculation. Then select a
ternary system and change one fraction. The phase fractions and residual
energy depend on the selected archive and method. The [Studio
walkthrough](../research/README.md#materials-research) gives other entry points.

The portable HTML runs locally without a service. It includes 3,870 searchable
calculations across 54 formulas, 36 binary envelopes and eight ternary systems.
These counts describe different datasets. The [private deployment
guide](deployment/RESEARCH_INDEXES.md) explains how to mount the complete
indexes. They contain **6,812,491 searchable calculations** across five
overlapping releases. Source licensing and normalization details are in the
[materials catalog](../research/materials.md).

## Findings that affect research decisions

| Question | Evidence and interpretation |
| --- | --- |
| Which screening method should run first? | On 8,192 held-out systems, character n-grams reached 0.6626 average precision. The adapted language model reached 0.6000. Combining the rankings reached 0.6672, but the paired interval for improvement over the character model includes zero. Use the simpler model as the baseline for the next trial. [Protocol, data and replay](../research/lm_transfer.md) |
| Does the energy predictor generalize? | Mean absolute error rose from 25.13 meV/atom on the selected formulas to 673.24 outside the screen. A broader model reduced the latter error to 149.14 in an exploratory comparison. Retain independent evaluation before using it to choose experiments. [Discovery study](../research/discovery.md) |
| What can a phase diagram establish? | The ternary calculations preserve the three input fractions. Independent linear programs checked 40 decompositions. The static calculation omits thermal disorder and kinetics. [Ternary method](../research/ternary.md) |
| Can a small total-energy change hide a gap error? | Diamond changed by about 21 meV in sampled gap between two earlier meshes even though its energy barely moved. The joint 24³ and 700 eV check passed both thresholds. A higher band at Γ still moved by 5.30 meV. Keep the [original series](../research/quantum.md) alongside the [follow-up](../research/diamond.md). |
| How can a measurement be checked? | The MOS study supports local quasi-static C–V tables, unit conversion, gate area, multiple sweeps and repeated biases. An independent checker can compare the export against the original file. Independent calibration and device validation remain open. [Verification instructions](../research/tcad.md) |
| What counts as evidence? | The graph contains 39,501 nodes and 47,783 links. A title match is a lead. Inspect the relation and underlying record before making a scientific or patent claim. [Evidence graph](../research/knowledge_graph.md) |

## Application and operations

| Area | Checks completed locally | Boundary |
| --- | --- | --- |
| Web and laboratory records | Production web build, sign-in, calibration, chain of custody, equipment status, keyboard navigation and the dashboard route sweep | Route rendering cannot validate every scientific method. Parameterized pages need their own records. |
| CVD | A different authorized reviewer approves a frozen draft revision. The worker checks the assigned organization and claim. Duplicate delivery and mixed-tenant reads are covered. | The real broker test substitutes deterministic software at the simulator boundary. It establishes no hardware or process qualification. [CVD guide](CVD-Data-Review.md) |
| Process monitoring | Six concurrent readings retained chronological moving ranges. Automatic checks apply only to individual I-MR charts with subgroup size one. Reviewed data retain zeros and distinguish missing or unevaluated points. | Operators must investigate flagged points. An acknowledged alert does not demonstrate correction. |
| Identity | Process control checks current membership and role. Account deactivation closes affected telemetry streams. Password replacement retires prior refresh sessions. Redis can share quotas across replicas. | Existing access tokens retain their normal expiry. Verify the ingress client-address policy and Redis availability in the operator environment. [Request limits](operations/REQUEST_LIMITS.md) |
| PostgreSQL | Two migration processes ran against one isolated database. Tests reused a pooled connection across organizations. A backup was restored into a fresh database and checked under the restricted application login. | Review owners, default grants, tenant policies, credentials and restore capacity before cutover. [Recovery guide](operations/BACKUP_RESTORE.md) |
| Monitoring | Local Prometheus, alert delivery and resolution checks, dashboard expressions and Kubernetes rendering | Provision the operator and configure real receivers and retention. [Monitoring](../k8s/monitoring/README.md) |

## Release checks

The local regression command starts each service suite in a separate Python
process. This prevents the three packages named `app` from sharing import
state. Use Python 3.12 with the service test dependencies and the
[research dependencies](../research/requirements.txt), Node 24, ngspice
and esbuild on PATH. Install `moto[s3]` version 5 for the optional storage
tests. The runner uses SQLite, local memory for quotas and simulation mode.
It leaves the separate CI coverage gates in place.

```sh
(cd apps/web && npm ci)
make verify-platform
```

To list the commands without executing them, run
`python scripts/verify_platform.py --list`. For a focused repeat, use
`python scripts/verify_platform.py --only shared analysis` or choose from
`process_control`, `lims`, `research`, `node` and `web`. The web group
checks that a dropped upstream connection can be retried once for a
bodyless read. It also checks that writes and HTTP error responses are
never replayed. The TypeScript check now requires zero diagnostics.

The following integration checks assume restored local inputs and a copy
of the distributed HTML in the checkout. Run as a non-root user. The
tenancy check covers the three cases skipped under SQLite and seven
manufacturing isolation checks under the application role. Both it and
the browser checks create disposable PostgreSQL clusters on loopback.

```sh
(cd apps/web && npm run build)
python -m research.tests.check_preview SPECTRA-Materials-Studio.html --published
python -m research.tests.check_tenancy
python -m research.tests.check_rate_storage --redis "$REDIS_SERVER"
python -m research.tests.check_cvd_broker --redis "$REDIS_SERVER"
SPECTRA_MATERIALS_DIR="$PWD/data-local/materials" \
  SPECTRA_REQUIRED_MATERIALS=pbe,bulk,2d,mp,oqmd \
  python -m research.tests.verify_application --parallel-migrations \
  --browser "$CHROMIUM" --redis "$REDIS_SERVER" --db data-local/pbe/alexandria.sqlite
```

Use the installed binary paths for `CHROMIUM` and `REDIS_SERVER`. Set
`SPECTRA_TEST_PG_BIN` when the PostgreSQL binaries are outside PATH. The
[backup drill](operations/BACKUP_RESTORE.md#local-recovery-test) requires
PostgreSQL 17. Test export parity separately to limit peak browser memory.

```sh
SPECTRA_MATERIALS_DIR="$PWD/data-local/materials" \
  python -m research.tests.check_mounted_studio data-local/pbe/alexandria.sqlite \
  --browser "$CHROMIUM" --esbuild "$(command -v esbuild)" --proxy \
  --compare-preview SPECTRA-Materials-Studio.html
```

The verified portable build contained 62 data blocks. Its 100 shared
downloads matched the authenticated edition byte for byte through 57 API
paths. Separate replay checks recalculated 35 crystal, wafer and microscopy
reports. Checks against the complete archive matched 58,546 projected
records across nine screens and 425 authenticated pages.

## Diffusion corrections and thermal limits

The diffusion endpoint takes depth in micrometres. The solver takes
nanometres. The endpoint now converts in both directions and compares
the introduced dopant with the opposing background at the junction.
Recalculate earlier diffusion results before reuse. The simulation
checks include analytical profiles, Gaussian moments, nonuniform
temperature sampling, grid convergence and prescribed boundary values.
The constant-source endpoint uses the error-function solution for both
accepted model names. The numerical Fick solver is tested separately.

The extended simulator checks are separate from `make verify-platform`.
All three accelerated ion implantation scenarios passed. The thermal
stability and recipe stress tests passed, but thermal cycling reported
**23.86% maximum overshoot** against a 10% limit. Its polling interval
can exceed an accelerated dwell. A separate deterministic replay sampled
every 0.1 simulated seconds for 50 seconds per transition, twice through
four setpoints. The first heating step exceeded its target by **26.04%**.
Repeating the replay yielded identical output. This is a software model
result. It provides no evidence of physical equipment performance.

```sh
python -m research.tests.check_thermal_response --enforce
```

This command currently exits with an error. Keep the model out of
equipment control. Revisit actuator lag, control response and sampling,
then repeat the checks without relaxing the limit.

## Remaining work before broader use

1. Rebuild and scan the service images for this branch. Restore the separate
   archives under their license terms. The 50–100 million calculation
   target needs additional validated source coverage.
2. Run a prospective scientific comparison on independent cohorts, including
   microscopy and calibrated device measurements. The present device model
   covers ideal equilibrium silicon. Industrial process and device simulation
   require further models and measured comparisons.
3. Provision operator-managed credentials, storage, monitoring, backup
   destinations and ingress. Verify broker and database failover, disaster
   recovery timings, load and alert delivery in the target environment.
4. Reconcile old queue records before worker rollout. Obtain independent
   operating and safety review before any equipment connection. The
   historical automatic CVD prediction and feedback chain remains disabled.
