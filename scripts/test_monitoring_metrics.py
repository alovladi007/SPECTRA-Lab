"""Offline checks for worker settings and real Grafana queries. No jobs or scrapes."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN = 'name="app.tasks.ion_tasks.execute_ion_run"'


def check_workers(env, commands, scrape_config):
    exporter = env["celery-exporter"]
    assert exporter["CE_PORT"] == "9540"
    jobs = {job["job_name"]: job for job in scrape_config["scrape_configs"]}
    targets = jobs["spectra-celery-exporter"]["static_configs"][0]["targets"]
    assert targets == ["celery-exporter:" + exporter["CE_PORT"]]
    for name in ("analysis", "process_control", "celery-worker", "pc-worker", "celery-beat"):
        settings = env[name]
        for key in ("CELERY_BROKER_URL", "CELERY_RESULT_BACKEND"):
            # Process control falls back to REDIS_URL. Analysis requires explicit overrides.
            fallback = settings["REDIS_URL"] if name in {"pc-worker", "process_control"} else None
            assert settings.get(key, fallback) == exporter["CE_BROKER_URL"], (name, key)
    queues = set()
    for name, expected in (
        ("celery-worker", {"cvd_runs", "diffusion_runs", "oxidation_runs", "monitoring", "celery"}),
        ("pc-worker", {"ion", "rtp"}),
    ):
        command = commands[name]
        assert "--events" in command, name
        actual = next(arg.split("=")[1] for arg in command if arg.startswith("--queues="))
        assert expected <= set(actual.split(",")), name
        queues.update(actual.split(","))
    assert queues == set(exporter["CE_QUEUES"].split(","))


def check_compose():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    names = (
        "analysis",
        "process_control",
        "celery-worker",
        "pc-worker",
        "celery-beat",
        "celery-exporter",
    )
    env = {n: dict(item.split("=", 1) for item in services[n]["environment"]) for n in names}
    commands = {n: shlex.split(services[n]["command"]) for n in ("celery-worker", "pc-worker")}
    assert "9540:9540" in services["celery-exporter"]["ports"]
    check_workers(
        env, commands, yaml.safe_load((ROOT / "infra/prometheus/prometheus.yml").read_text())
    )


def check_overlay(name):
    output = subprocess.check_output(["kustomize", "build", ROOT / "k8s/overlays" / name])
    docs = {(d["kind"], d["metadata"]["name"]): d for d in yaml.safe_load_all(output)}
    env, commands = {}, {}
    for app in (
        "analysis-service",
        "process-control-service",
        "celery-worker",
        "pc-worker",
        "celery-beat",
        "celery-exporter",
    ):
        container = docs["Deployment", app]["spec"]["template"]["spec"]["containers"][0]
        key = {"analysis-service": "analysis", "process-control-service": "process_control"}.get(
            app, app
        )
        env[key] = {v["name"]: v.get("value") for v in container["env"]}
        commands[key] = container.get("command", [])
        if app == "celery-exporter":
            port = docs["Service", app]["spec"]["ports"][0]
            assert port["port"] == container["ports"][0]["containerPort"] == 9540
            assert port["targetPort"] == container["ports"][0]["name"]
    scrape = next(
        d["data"]["prometheus.yml"]
        for (kind, key), d in docs.items()
        if kind == "ConfigMap" and key.startswith("spectra-scrape-")
    )
    check_workers(env, commands, yaml.safe_load(scrape))


def check_dashboards():
    # A missing API, two replicas of another, one unrelated maintenance task,
    # no 5xx responses and no worker-local registry. Use the provisioned expressions.
    data = {
        'up{job="spectra-analysis",instance="a"}': "1",
        'up{job="spectra-analysis",instance="b"}': "1",
        'up{job="spectra-lims"}': "1",
        'up{job="spectra-process_control"}': "0",
        'up{job="spectra-celery-exporter"}': "1",
        'up{job="spectra-pushgateway"}': "1",
        'spectra_db_pool_saturation{service="analysis",instance="a"}': "0.75",
        'spectra_http_inprogress_analysis{service="analysis"}': "2",
        'spectra_http_inprogress_lims{service="lims"}': "3",
        'spectra_http_requests_total{service="analysis",status="200"}': "0+60",
        'spectra_http_request_duration_seconds_bucket{service="analysis",le="1"}': "0+60",
        'spectra_http_request_duration_seconds_bucket{service="analysis",le="+Inf"}': "0+60",
        'celery_worker_up{hostname="worker1"}': "1",
        'celery_queue_length{queue_name="ion"}': "2",
        'celery_queue_length{queue_name="celery"}': "9",
        'celery_task_started_total{name="app.tasks.maintenance.cleanup_old_task_results"}': "0+4",
        f"celery_task_failed_total{{{RUN}}}": "0+1",
        f"celery_task_succeeded_total{{{RUN}}}": "0+3",
        'celery_task_succeeded_total{name="app.tasks.maintenance.cleanup_old_task_results"}': "0+4",
        f'celery_task_runtime_bucket{{{RUN},le="1"}}': "0+3",
        f'celery_task_runtime_bucket{{{RUN},le="+Inf"}}': "0+3",
        'spectra_spc_alerts_total{rule="rule1",severity="critical"}': "0+1",
    }
    for module in ("ion", "rtp", "cvd", "diffusion", "oxidation"):
        task = f"app.tasks.{module}_tasks.execute_{module}_run"
        data[f'celery_task_started_total{{name="{task}"}}'] = "0+4"
    queries = {}
    for path in (ROOT / "infra/grafana/dashboards").glob("*.json"):
        for panel in json.loads(path.read_text())["panels"]:
            (target,) = panel["targets"]
            assert panel["title"] not in queries, panel["title"]
            queries[panel["title"]] = target["expr"]
            assert "{{task_name}}" not in target.get("legendFormat", "")

    def sample(expr, value):
        return {"expr": expr, "eval_time": "1h", "exp_samples": [{"labels": "{}", "value": value}]}

    checks = [sample(f"count({expr}) > bool 0", 1) for expr in queries.values()]
    checks.extend(
        [
            sample(queries["APIs reporting metrics (of 3)"], 2),
            sample(queries["HTTP in-progress (all services)"], 5),
            sample(queries["Task failure rate (1h)"], 0.125),
            sample("count(" + queries["Run tasks started per second"] + ")", 5),
            sample(queries["Run tasks returned normally (1h)"], 180),
            sample(queries["Run tasks that raised errors (1h)"], 60),
            sample("sum(" + queries["Pending messages in process queues"] + ")", 2),
        ]
    )
    inputs = [{"series": key, "values": values + "x60"} for key, values in data.items()]
    tests = [{"interval": "1m", "input_series": inputs, "promql_expr_test": checks}]
    # A missing first failure series means zero failures only with observed successes.
    ratio = queries["Task failure rate (1h)"]
    for counter, expected in [("failed", 1), ("succeeded", 0), (None, None)]:
        series = [{"series": f"celery_task_{counter}_total", "values": "0+1x60"}] if counter else []
        test = sample(ratio, expected)
        if expected is None:
            test["exp_samples"] = []
        tests.append({"interval": "1m", "input_series": series, "promql_expr_test": [test]})
    with TemporaryDirectory() as folder:
        file = Path(folder) / "dashboard-tests.yml"
        file.write_text(yaml.safe_dump({"tests": tests}))
        subprocess.run(["promtool", "test", "rules", file], check=True)
    print(f"Checked {len(queries)} Grafana queries and {len(tests)} metric scenarios")


if __name__ == "__main__":
    check_compose()
    for overlay in ("monitored-staging", "monitored-production"):
        check_overlay(overlay)
    print("Worker and exporter settings match in Compose and both monitored overlays")
    check_dashboards()
