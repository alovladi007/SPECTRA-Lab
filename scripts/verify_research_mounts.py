#!/usr/bin/env python3
"""Validate private research deployments offline. Never starts services or contacts a cluster."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yml"
OVERLAY = ROOT / "research/compose.verified.yml"
CLAIM = "spectra-research-indexes"
VOLUME = "research-indexes"
ENV = {
    "SPECTRA_ALEXANDRIA_DB": "/opt/spectra/alexandria.sqlite",
    "SPECTRA_MATERIALS_DIR": "/opt/spectra/materials",
    "SPECTRA_REQUIRED_MATERIALS": "pbe,bulk,2d,mp,oqmd",
}
FILES = {
    ENV["SPECTRA_ALEXANDRIA_DB"]: "pbe/alexandria.sqlite",
    **{
        f"/opt/spectra/materials/{k}.sqlite": f"materials/{k}.sqlite"
        for k in ("bulk", "2d", "mp", "oqmd")
    },
}


def check_indexes(root):
    """Lightweight layout check. The analysis API verifies content at startup."""
    root = root.resolve(strict=True)
    size = 0
    for relative in FILES.values():
        path = root / relative
        assert path.is_file() and path.resolve() == path, f"Missing or linked index: {relative}"
        with path.open("rb") as handle:
            assert handle.read(16) == b"SQLite format 3\x00", f"Invalid header: {relative}"
        size += path.stat().st_size
    print(f"Five regular SQLite files, {size:,} bytes. Headers and layout only.")


def render_k8s(name):
    command = ["kustomize", "build"] if shutil.which("kustomize") else ["kubectl", "kustomize"]
    data = subprocess.check_output([*command, ROOT / "k8s/overlays" / name])
    objects = {}
    for obj in yaml.safe_load_all(data):
        key = (obj["kind"], obj["metadata"]["name"])
        assert key not in objects, f"Duplicate manifest {key}"
        objects[key] = obj
    return objects


def kubernetes(schema):
    baseline = render_k8s("production")
    deployed = render_k8s("research-production")
    target = ("Deployment", "analysis-service")
    ingress = ("Ingress", "spectra-lab-ingress")
    for value in (*ENV, CLAIM):
        assert value not in str(baseline), f"Unexpected research setting in production: {value}"
    example = ROOT / "k8s/components/research-indexes/claim.example.yaml"
    claim = yaml.safe_load(example.read_text())
    assert claim["kind"] == "PersistentVolumeClaim"
    assert claim["metadata"] == {"name": CLAIM, "namespace": "spectra-lab-production"}
    assert claim["spec"]["volumeName"] and claim["spec"]["storageClassName"] == ""
    assert claim["spec"]["volumeMode"] == "Filesystem"
    assert claim["spec"]["accessModes"] == ["ReadOnlyMany"]
    if schema:
        from kubernetes_validate import validate

        validate(claim, schema, strict=True)
    assert deployed.keys() == baseline.keys() - {ingress}
    for key, obj in deployed.items():
        assert key[0] not in {"Secret", "Ingress", "PersistentVolume", "PersistentVolumeClaim"}
        if key[0] == "Service":
            assert obj["spec"].get("type", "ClusterIP") == "ClusterIP"
        if key != target:
            assert obj == baseline[key], f"Unexpected workload or network change: {key}"
        if schema:
            validate(obj, schema, strict=True)

    # Build the expected Deployment from the actual production render. Equality
    # checks the other containers and the migration init container as well.
    expected = deepcopy(baseline[target])
    assert expected["metadata"]["namespace"] == "spectra-lab-production"
    spec = expected["spec"]
    spec["progressDeadlineSeconds"] = 900
    pod = spec["template"]["spec"]
    pod["automountServiceAccountToken"] = False
    pod["volumes"].insert(
        0, {"name": VOLUME, "persistentVolumeClaim": {"claimName": CLAIM, "readOnly": True}}
    )
    (api,) = [c for c in pod["containers"] if c["name"] == "analysis"]
    security = api["securityContext"]
    assert security["runAsNonRoot"] and security["runAsUser"] == 1000
    assert not security["allowPrivilegeEscalation"] and security["readOnlyRootFilesystem"]
    assert "ALL" in security["capabilities"]["drop"]
    assert api["startupProbe"]["httpGet"]["path"] == "/health"
    assert api["readinessProbe"]["httpGet"]["path"] == "/ready"
    api["startupProbe"].update(periodSeconds=5, failureThreshold=120)
    api["env"][:0] = [{"name": k, "value": v} for k, v in ENV.items()]
    api["volumeMounts"][:0] = [
        {"name": VOLUME, "mountPath": path, "subPath": source, "readOnly": True}
        for path, source in FILES.items()
    ]
    assert deployed[target] == expected, "Unexpected deployment fields or mount permissions"
    print(
        f"Kubernetes: {len(deployed)} private objects, analysis-only PVC, "
        f"600 s startup grace" + (f", strict schema {schema}" if schema else "")
    )


class _Replace(list):
    """Preserve Compose's explicit sequence replacement for structural checks."""


class _ComposeLoader(yaml.SafeLoader):
    pass


_ComposeLoader.add_constructor(
    "!override", lambda loader, node: _Replace(loader.construct_sequence(node, deep=True))
)


def source(value, variables):
    """The overlay permits only required variable interpolation and fixed filenames."""
    match = re.fullmatch(r"\$\{([A-Z_]+):\?[^}]+\}(/[a-z0-9]+\.sqlite)?", value)
    assert match, "Bind source must use a required host variable"
    name, suffix = match.groups()
    return variables[name] + (suffix or "")


def check_bindings(bindings, directory, *, native=False):
    assert len(bindings) == len(FILES)
    assert {v["target"] for v in bindings} == FILES.keys()
    for mount in bindings:
        assert mount["type"] == "bind" and mount["read_only"] is True
        assert mount["source"] == str(directory / FILES[mount["target"]])
        # Native config may omit a false field during normalization.
        assert (mount.get("bind") or {}).get("create_host_path", False) is False
        if not native:
            assert mount["bind"] == {"create_host_path": False}
            assert set(mount) == {"type", "source", "target", "read_only", "bind"}


def compose_contract(directory, variables):
    """Check the exact patch against the base without implementing a Compose parser."""
    base = yaml.safe_load(COMPOSE.read_text())["services"]
    for value in ENV:
        assert value not in str(base), f"Unexpected default setting: {value}"
    for partial in ("index", "materials"):
        assert (
            "SPECTRA_REQUIRED_MATERIALS"
            not in (ROOT / f"research/compose.{partial}.yml").read_text()
        )

    document = yaml.load(OVERLAY.read_text(), Loader=_ComposeLoader)
    assert set(document) == {"x-index-file", "services"}
    patches = document["services"]
    assert set(patches) == {name for name, svc in base.items() if svc.get("ports")}
    for name, patch in patches.items():
        assert isinstance(patch["ports"], _Replace), f"{name} must replace inherited ports"
        if name == "web":
            assert patch["ports"] == ["127.0.0.1:3012:3012"]
            assert set(patch) == {"ports", "depends_on"}
            assert set(patch["depends_on"]) == set(base["web"]["depends_on"])
            assert patch["depends_on"]["analysis"]["condition"] == "service_healthy"
        elif name != "analysis":
            assert patch == {"ports": []}, f"Unexpected mount or service change: {name}"
    api = patches["analysis"]
    assert set(api) == {
        "ports",
        "command",
        "user",
        "cap_drop",
        "security_opt",
        "healthcheck",
        "environment",
        "volumes",
    }
    assert api["ports"] == [] and api["environment"] == ENV
    assert api["command"] == ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
    assert api["user"] == "10001" and api["cap_drop"] == ["ALL"]
    assert api["security_opt"] == ["no-new-privileges:true"]
    assert api["healthcheck"] == {
        "test": ["CMD", "curl", "-fsS", "http://127.0.0.1:8001/ready"],
        "start_period": "10m",
    }
    assert isinstance(api["volumes"], _Replace), "Development mounts must be replaced"
    mounts = [dict(v, source=source(v["source"], variables)) for v in api["volumes"]]
    check_bindings(mounts, directory)
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert all(
        path in ignored
        for path in ("/data-local/", "/artifacts/", "/SPECTRA-Alexandria-PBE.tar.xz")
    )
    print("Compose overlay: five required file binds, image code, private services, loopback web")


def native_compose(directory, variables, required):
    # Ignore operator credentials, local .env files and any Docker daemon.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(directory),
        "DOCKER_CONFIG": str(directory),
        "DOCKER_HOST": f"unix://{directory}/no-engine.sock",
        "COMPOSE_DISABLE_ENV_FILE": "1",
        **{
            k: "render-only"
            for k in (
                "POSTGRES_PASSWORD",
                "MINIO_ROOT_PASSWORD",
                "GF_SECURITY_ADMIN_PASSWORD",
                "JWT_SECRET",
            )
        },
        **variables,
    }
    if (
        shutil.which("docker")
        and subprocess.run(
            ["docker", "compose", "version"], env=env, capture_output=True
        ).returncode
        == 0
    ):
        cli = ["docker", "compose"]
    elif shutil.which("docker-compose"):
        cli = ["docker-compose"]
    elif required:
        raise SystemExit("Docker Compose with !override support is required for this check")
    else:
        print("Docker Compose unavailable: native config check skipped")
        return
    empty = directory / "empty.env"
    empty.touch()
    command = [
        *cli,
        "--env-file",
        empty,
        "--profile",
        "*",
        "-p",
        "research-mount-check",
        "-f",
        COMPOSE,
        "-f",
        OVERLAY,
        "config",
        "--format",
        "json",
    ]
    services = json.loads(subprocess.check_output(command, cwd=ROOT, env=env))["services"]
    for name, service in services.items():
        if name == "web":
            (port,) = service["ports"]
            assert (port["host_ip"], str(port["published"]), port["target"]) == (
                "127.0.0.1",
                "3012",
                3012,
            )
            assert service["depends_on"]["analysis"]["condition"] == "service_healthy"
        else:
            assert not service.get("ports"), f"Unexpected published port: {name}"
        if name != "analysis":
            assert not ENV.keys() & service.get("environment", {}).keys()
            assert all(
                not v["target"].startswith("/opt/spectra") for v in service.get("volumes", [])
            )
    api = services["analysis"]
    assert all(api["environment"][k] == v for k, v in ENV.items())
    assert api["healthcheck"]["start_period"] in {"10m", "10m0s", "600s"}
    check_bindings(api["volumes"], directory, native=True)
    for missing in variables:
        result = subprocess.run(command, cwd=ROOT, env={**env, missing: ""}, capture_output=True)
        assert result.returncode and missing.encode() in result.stderr
    print("Docker Compose native config: private merge and missing-variable checks passed")


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema",
        help="Validate all Kubernetes objects against a local kubernetes-validate schema",
    )
    parser.add_argument(
        "--require-compose", action="store_true", help="Fail if native Docker Compose is missing"
    )
    parser.add_argument(
        "--index-root", type=Path, help="Check the local five-file layout and SQLite headers"
    )
    args = parser.parse_args()
    if args.index_root:
        check_indexes(args.index_root)
    with tempfile.TemporaryDirectory(prefix="research-mounts-") as tmp:
        directory = Path(tmp).resolve()
        variables = {
            "ALEXANDRIA_HOST_FILE": str(directory / "pbe/alexandria.sqlite"),
            "MATERIALS_HOST_DIR": str(directory / "materials"),
        }
        compose_contract(directory, variables)
        native_compose(directory, variables, args.require_compose)
    kubernetes(args.schema)


if __name__ == "__main__":
    main()
