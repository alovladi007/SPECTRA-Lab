# Why this directory exists

Kustomize's `configMapGenerator` resolves `files:` paths relative to
the kustomization.yaml that declares them. The canonical backup
script lives at the repo root in `scripts/backup_postgres.sh` (so
operators can run it directly during incident response without first
extracting it from a pod). Symlinking it under
`k8s/base/backup/scripts/` lets kustomize package the same file into
a ConfigMap without duplication.

If you change the symlink target, mirror the change in
`k8s/base/backup/kustomization.yaml` under `configMapGenerator.files`.
