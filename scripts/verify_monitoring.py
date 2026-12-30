"""Render both optional Kubernetes overlays and test alert delivery on loopback.

No cluster connection is used. The live check excludes the application's real
backups and brokers and never uses an operator webhook or external address.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
MON = ROOT / "k8s/monitoring"


def rendered(env, schema):
    output = subprocess.check_output(
        ["kustomize", "build", ROOT / "k8s" / "overlays" / ("monitored-" + env)]
    )
    documents = list(yaml.safe_load_all(output))
    objects = {(d["kind"], d["metadata"]["name"]): d for d in documents}
    assert len(documents) == len(objects)
    ns = "spectra-lab-production" if env == "production" else "spectra-lab"
    if schema:
        from kubernetes_validate import validate

        for resource in documents:
            validate(resource, schema, strict=True)
    for d in documents:
        if d["kind"] not in {"Namespace", "ClusterRole", "ClusterRoleBinding"}:
            assert d["metadata"].get("namespace") == ns, d["metadata"]["name"]

    def config(name):
        matches = [
            d
            for (kind, k), d in objects.items()
            if kind == "ConfigMap" and (k == name or k.startswith(name + "-"))
        ]
        assert len(matches) == 1, name
        return matches[0]

    check_database(objects, config, env)
    backups = config("backup-config")
    assert backups["data"]["PUSHGATEWAY_URL"] == "http://pushgateway:9091"
    for task in ("minio-mirror", "postgres-backup"):
        pod = objects["CronJob", task]["spec"]["jobTemplate"]["spec"]["template"]
        assert pod["metadata"]["labels"]["app.kubernetes.io/component"] == "backup"
        ref = next(
            e["valueFrom"]["configMapKeyRef"]
            for e in pod["spec"]["containers"][0]["env"]
            if e["name"] == "PUSHGATEWAY_URL"
        )
        assert ref == {"name": backups["metadata"]["name"], "key": "PUSHGATEWAY_URL"}
    for name in ("prometheus", "alertmanager", "pushgateway", "grafana", "celery-exporter"):
        spec = objects["Deployment", name]["spec"]["template"]["spec"]
        assert not spec["automountServiceAccountToken"]
        assert "@sha256:" in spec["containers"][0]["image"]
        service = objects["Service", name]["spec"]
        assert service["type"] == "ClusterIP"
        assert ("NetworkPolicy", "metrics-" + name) in objects
        for vol in spec.get("volumes", []):
            for src in vol.get("projected", {}).get("sources", []):
                assert ("ConfigMap", src["configMap"]["name"]) in objects
    for app in ("analysis", "lims", "process-control"):
        selector = objects["Service", app + "-metrics"]["spec"]["selector"]
        pod = objects["Deployment", app + "-service"]["spec"]["template"]
        assert all(pod["metadata"]["labels"][k] == v for k, v in selector.items())
    dashboards = config("spectra-dashboards")["data"]
    assert (
        len(
            {json.loads(text)["uid"] for file, text in dashboards.items() if file.endswith(".json")}
        )
        == 5
    )
    assert (
        config("spectra-alerts")["data"]["alerts.yml"]
        == (ROOT / "infra/prometheus/alerts.yml").read_text()
    )
    print(
        env,
        len(objects),
        "resources, three headless selectors, five dashboards, both backup targets",
    )


def check_database(objects, config, env):
    """Check which principal each pod receives, including worker deployments."""

    def secret(container, name):
        (item,) = (e for e in container["env"] if e["name"] == name)
        return item["valueFrom"]["secretKeyRef"]

    pg = objects["StatefulSet", "postgres"]["spec"]["template"]["spec"]
    data = pg["containers"][0]
    assert next(v["value"] for v in data["env"] if v["name"] == "POSTGRES_DB") == "spectra_lab"
    assert "listen_addresses = '*'" in config("postgres-config")["data"]["postgresql.conf"]
    assert pg["securityContext"]["runAsUser"] == 70
    (rule,) = objects["NetworkPolicy", "postgres-clients"]["spec"]["ingress"]
    assert rule["ports"] == [{"protocol": "TCP", "port": 5432}]
    (client,) = rule["from"][0]["podSelector"]["matchExpressions"]
    assert client["operator"] == "In"
    apps = (
        "analysis-service",
        "lims-service",
        "process-control-service",
        "celery-worker",
        "celery-beat",
        "pc-worker",
    )
    for name in apps:
        pod = objects["Deployment", name]["spec"]["template"]
        assert pod["metadata"]["labels"][client["key"]] in client["values"]
        container = pod["spec"]["containers"][0]
        assert secret(container, "DATABASE_URL") == {
            "name": "database-credentials",
            "key": "postgres-url",
        }
        assert not any(
            v["name"] in {"ALEMBIC_DATABASE_URL", "SPECTRA_APP_DB_PASSWORD"}
            for v in container["env"]
        )
        if name == "analysis-service":
            (migration,) = pod["spec"]["initContainers"]
            assert secret(migration, "ALEMBIC_DATABASE_URL") == {
                "name": "migration-credentials",
                "key": "postgres-url",
            }
            assert secret(migration, "SPECTRA_APP_DB_PASSWORD") == {
                "name": "spectra-app-db",
                "key": "password",
            }
    backup = objects["CronJob", "postgres-backup"]["spec"]["jobTemplate"]["spec"]["template"]
    assert backup["metadata"]["labels"][client["key"]] in client["values"]
    assert secret(backup["spec"]["containers"][0], "DATABASE_URL") == {
        "name": "postgres-backup-credentials",
        "key": "postgres-url",
    }
    if env == "staging":
        from base64 import b64decode
        from urllib.parse import urlsplit

        def read(name, key="postgres-url"):
            return b64decode(objects["Secret", name]["data"][key]).decode()

        owner, app, backup = [
            urlsplit(read(name))
            for name in (
                "migration-credentials",
                "database-credentials",
                "postgres-backup-credentials",
            )
        ]
        assert all(
            u.hostname == "postgres" and u.port == 5432 and u.path == "/spectra_lab"
            for u in (owner, app, backup)
        )
        assert owner.username == read("postgres-credentials", "username")
        assert owner.password == read("postgres-credentials", "password")
        assert app.username == "spectra_app" and app.password == read("spectra-app-db", "password")
        assert (
            backup.scheme == "postgresql" and len({u.username for u in (owner, app, backup)}) == 3
        )


def address():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return "127.0.0.1:" + str(sock.getsockname()[1])


def wait_for(check, message, timeout=60):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if check():
            return
        time.sleep(0.25)
    raise RuntimeError(message)


@contextmanager
def server(work, names, *args):
    exe = next((shutil.which(n) for n in names if shutil.which(n)), None)
    if not exe:
        raise RuntimeError("Required binary missing: " + names[0])
    host = address()
    with (work / (names[0] + ".log")).open("w+") as log:
        proc = subprocess.Popen(
            [exe, "--web.listen-address=" + host, *args], cwd=work, stdout=log, stderr=log
        )
        try:

            def ready():
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read()[-1600:])
                try:
                    with urllib.request.urlopen("http://" + host + "/-/ready", timeout=2) as r:
                        return r.status == 200
                except OSError:
                    return False

            wait_for(ready, names[0] + " failed readiness")
            yield host
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def post_minio_metric(gateway):
    """Exercise only the post-copy metric block. No mc binary or credentials."""
    file = ROOT / "k8s/base/backup/minio-mirror-cronjob.yaml"
    job = next(yaml.safe_load_all(file.read_text()))
    spec = job["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    script = spec["containers"][0]["args"][0]
    block = script[script.index('if [ -n "${PUSHGATEWAY_URL:-}" ]; then') :]
    # Even if the script changes later, only make metric helpers available.
    assert "mc " not in block and "S3_" not in block
    with tempfile.TemporaryDirectory() as folder:
        for name in ("curl", "date"):
            binary = shutil.which(name)
            if not binary:
                raise RuntimeError(f"Required binary missing: {name}")
            (Path(folder) / name).symlink_to(binary)
        output = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", block],
            env={"PATH": folder, "PUSHGATEWAY_URL": "http://" + gateway},
            capture_output=True,
            check=True,
            text=True,
            timeout=15,
            executable=shutil.which("bash"),
        )
        assert "pushed success metric" in output.stdout, output.stderr


def smoke():
    events = []

    class Sink(BaseHTTPRequestHandler):
        def do_POST(self):
            events.extend(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))["alerts"]
            )
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    def received(state):
        return any(
            x["status"] == state
            and x["labels"].get("target") == "minio"
            and x["labels"]["alertname"] == "MissingBackupTarget"
            for x in events
        )

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        work = Path(tmp)
        listener = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Sink))
        thread = threading.Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        stack.callback(listener.shutdown)
        gateway = stack.enter_context(
            server(work, ["pushgateway", "prometheus-pushgateway"], "--persistence.file=backup.db")
        )

        def postgres_success():
            req = urllib.request.Request(
                "http://" + gateway + "/metrics/job/spectra_backup/target/postgres",
                (f"backup_last_success_timestamp_seconds {int(time.time())}\n").encode(),
                headers={"Content-Type": "text/plain; version=0.0.4"},
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                assert response.status in (200, 202)

        postgres_success()
        (work / "webhook-url").write_text("http://127.0.0.1:" + str(listener.server_port) + "/")
        routing = yaml.safe_load((MON / "alertmanager.yml").read_text())
        routing["receivers"][0]["webhook_configs"][0]["url_file"] = str(work / "webhook-url")
        routing["route"].update(group_wait="1s", group_interval="2s")
        (work / "routing.yml").write_text(yaml.safe_dump(routing))
        alerts = stack.enter_context(
            server(
                work,
                ["alertmanager", "prometheus-alertmanager"],
                "--cluster.listen-address=",
                "--config.file=routing.yml",
                "--storage.path=alert-data",
            )
        )
        config = yaml.safe_load((MON / "prometheus.yml").read_text())
        config["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] = [alerts]
        config["global"].update(scrape_interval="1s", scrape_timeout="1s", evaluation_interval="1s")
        # Keep every job and rule on loopback. Only the gateway job should
        # see backup metrics. Other jobs read Alertmanager metrics instead.
        for job in config["scrape_configs"]:
            job.pop("dns_sd_configs", None)
            local = gateway if job["job_name"] == "spectra-pushgateway" else alerts
            job["static_configs"] = [{"targets": [local]}]
        config["rule_files"] = ["alerts.yml", "presence.yml"]
        rules = yaml.safe_load((MON / "presence.yml").read_text())
        for rule in rules["groups"][0]["rules"]:
            if rule["alert"] == "MissingBackupTarget":
                rule["for"] = "15s"  # allow initial service discovery and scrape
        (work / "prometheus.yml").write_text(yaml.safe_dump(config))
        (work / "presence.yml").write_text(yaml.safe_dump(rules))
        shutil.copyfile(ROOT / "infra/prometheus/alerts.yml", work / "alerts.yml")
        stack.enter_context(
            server(work, ["prometheus"], "--config.file=prometheus.yml", "--storage.tsdb.path=tsdb")
        )
        wait_for(lambda: received("firing"), "Missing MinIO backup alert never fired", 90)
        assert not any(e["labels"].get("target") == "postgres" for e in events), [
            e["labels"] for e in events
        ]
        post_minio_metric(gateway)
        wait_for(lambda: received("resolved"), "Missing MinIO backup alert never resolved", 90)
        print(
            "Verified firing and resolution for an absent MinIO metric while PostgreSQL remained present"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema", help="Validate resources with kubernetes-validate at this Kubernetes version"
    )
    parser.add_argument(
        "--exercise", action="store_true", help="Run local Prometheus, Alertmanager and Pushgateway"
    )
    args = parser.parse_args()
    for name in ("staging", "production"):
        rendered(name, args.schema)
    if args.exercise:
        smoke()
