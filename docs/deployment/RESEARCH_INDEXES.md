# Deploy the five research indexes privately

Use these opt-in configurations when the analysis API must start with all five searchable sources. The standard Compose stack, ordinary Kubernetes overlays, partial-index Compose files and standalone Studio keep their existing behavior.

Both configurations supply the same settings to the **analysis API only**.

| Setting | Value |
| --- | --- |
| `SPECTRA_ALEXANDRIA_DB` | `/opt/spectra/alexandria.sqlite` |
| `SPECTRA_MATERIALS_DIR` | `/opt/spectra/materials` |
| `SPECTRA_REQUIRED_MATERIALS` | `pbe,bulk,2d,mp,oqmd` |

## Prepare an immutable snapshot

Use the verified files and compatible SPECTRA images from the same release. Keep the following paths relative to the snapshot root. For a local checkout that root is typically `data-local`.

| Source | Snapshot file | API mount |
| --- | --- | --- |
| Alexandria PBE | `pbe/alexandria.sqlite` | `/opt/spectra/alexandria.sqlite` |
| JARVIS bulk | `materials/bulk.sqlite` | `/opt/spectra/materials/bulk.sqlite` |
| JARVIS 2D | `materials/2d.sqlite` | `/opt/spectra/materials/2d.sqlite` |
| Materials Project | `materials/mp.sqlite` | `/opt/spectra/materials/mp.sqlite` |
| OQMD | `materials/oqmd.sqlite` | `/opt/spectra/materials/oqmd.sqlite` |

Use regular files with completed SQLite checkpoints. Ensure the API identity can read each file. Keep the underlying snapshot immutable for the lifetime of every replica. Use a dedicated read-only export for Kubernetes. The current files total about 1.31 GiB.

Both configurations mount individual files. The release catalog ships in the analysis image and the SQLite files contain source provenance. Keep archive parts, training inputs, model weights and operator credentials outside the export. The root `.dockerignore` excludes local research data and release archives from service build contexts. Review [source provenance and access terms](../../research/materials.md) before sharing an installation, particularly the Materials Project snapshot.

## Verify the deployment files offline

Run from the repository root with Python, PyYAML and either Kustomize or kubectl. The checker compares production and private renders, tests the Compose overlay and, when the Compose CLI is available, checks the native merged configuration with isolated placeholder inputs. It starts no containers and uses no cluster connection.

```sh
python scripts/verify_research_mounts.py --index-root data-local
```

The optional `--index-root` check reads only file headers and validates paths. For a release gate, require the native Compose renderer and strict schema validation with the locally installed `kubernetes-validate` package.

```sh
python scripts/verify_research_mounts.py --require-compose --schema 1.32.0 --index-root data-local
```

## Docker Compose

Use an isolated local development installation with prebuilt images and the usual Compose credentials already supplied. The base stack runs migrations and demo seeding, so use a disposable application database. Choose a Docker Compose version supporting [`!override`](https://docs.docker.com/reference/compose-file/merge/#replace-value). Use the verified overlay directly with the base.

```sh
export ALEXANDRIA_HOST_FILE="$PWD/data-local/pbe/alexandria.sqlite"
export MATERIALS_HOST_DIR="$PWD/data-local/materials"
docker compose -f docker-compose.yml -f research/compose.verified.yml config --quiet
```

Both host variables are required. Specify absolute paths on the Docker host. File binds disable automatic host path creation. The API runs as UID 10001, drops all capabilities and uses its packaged code. Only the web proxy publishes a host port, on `127.0.0.1:3012`. Internal service names and ports stay available on the Compose network.

To start the web UI and its dependencies with the existing local images, run the following command in the isolated installation.

```sh
docker compose -f docker-compose.yml -f research/compose.verified.yml up -d --no-build --pull never web
```

The web service waits for the API readiness check. Its ten-minute startup allowance covers initial index verification. Open [Research studio](http://127.0.0.1:3012/dashboard/research) and sign in.

## Kubernetes

Use the [production prerequisites](PRODUCTION_RUNBOOK.md) for images, namespace and externally provisioned credentials. The private overlay references the existing claim `spectra-research-indexes` in `spectra-lab-production`. The storage operator must prepare and bind it before deployment. The research component creates no additional storage or secrets. The private overlay omits the sample Ingress.

The [example claim](../../k8s/components/research-indexes/claim.example.yaml) is separate from the Kustomization. It selects an existing 2 GiB or larger filesystem volume by name, with an empty storage class to prevent dynamic provisioning. Adapt the volume name to the prepared snapshot. Use storage with multi-node read access for production replicas and rolling updates. Ensure UID 1000 or group 1000 can read the files. The workload sets the claim and all five [subpath mounts](https://kubernetes.io/docs/concepts/storage/volumes/#using-subpath) read-only. The migration init container and workers receive no index mount.

Inspect the manifests offline before using your normal release process with `k8s/overlays/research-production` as its target.

```sh
kubectl kustomize k8s/overlays/research-production
```

The render includes only internal services. An existing cluster may already have Ingress or other external routes. Applying a manifest without an Ingress leaves such routes in place. Check the target namespace and routing policy before rollout. For a custom private deployment, add `k8s/components/research-indexes` as a Kustomize component to the site's existing overlay. The component itself changes only the analysis Deployment and preserves the site's network policy.

The production overlay requests five analysis replicas and spreads them across distinct nodes. Allow room for a surge replica when rolling out an update. Each cold replica verifies the same snapshot, so check storage throughput as well as node capacity.

The startup probe allows 120 checks at five-second intervals before a failed startup triggers a restart. The Deployment progress deadline is 900 seconds. The standard liveness and readiness endpoints remain `/health` and `/ready`. For a local inspection of an authorized running installation, forward the web service to loopback.

```sh
kubectl -n spectra-lab-production port-forward --address 127.0.0.1 service/frontend-service 3012:80
```

## Confirm and recover

Sign in and open **Research studio → Materials search → Source coverage**. Check the authenticated `GET /api/v1/research/materials/mounts` response in the browser network panel. Each of `pbe`, `bulk`, `2d`, `mp` and `oqmd` should report `ready`.

A missing or rejected required file prevents API startup. If readiness later fails, inspect application logs for the affected source, then check file paths, access permissions, the release catalog and database availability. Keep the prior verified snapshot until the rollout succeeds. Recover by pointing a new deployment at the prior snapshot and matching images. Never replace a file in place while it is mounted. Returning to the ordinary deployment configuration removes the five-source requirement and restores its normal network settings, so review exposure before switching.
