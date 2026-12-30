"""Check the packaged web app against disposable, migrated local services.

Run after npm run build in apps/web. The owner role only runs setup.
The three services use spectra_app. Redis, PostgreSQL, and the web services
all listen on private loopback ports. No existing database is used.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

from playwright.sync_api import sync_playwright

from research.tests.local_postgres import local_database
from research.tests.smoke_studio import ROOT, WEB, exercise, packaged_web, port, server


@contextmanager
def cache(work, binary):
    import redis

    number = port()
    key = secrets.token_hex(32)
    cfg = work / "redis.conf"
    cfg.write_text(f'bind 127.0.0.1\nport {number}\nrequirepass {key}\nsave ""\nappendonly no\n')
    cfg.chmod(0o600)
    proc = subprocess.Popen([binary, cfg], cwd=work, stdout=subprocess.DEVNULL)
    try:
        with redis.Redis(
            host="127.0.0.1", port=number, password=key, socket_connect_timeout=1
        ) as client:
            for _ in range(80):
                if proc.poll() is not None:
                    raise RuntimeError("Redis exited during startup")
                try:
                    if client.ping():
                        break
                except redis.ConnectionError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Redis did not become ready")
        yield f"redis://:{key}@127.0.0.1:{number}/0"
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)


def run_pages(root, work, browser):
    # Use the checkout's tests with an explicit local Chromium and isolated output.
    cfg = work / "playwright.config.cjs"
    settings = {
        "testDir": str(WEB / "e2e"),
        "outputDir": str(work / "test-output"),
        "timeout": 90000,
        "workers": 1,
        "reporter": "list",
        "use": {
            "baseURL": root,
            "launchOptions": {"executablePath": str(browser), "args": ["--disable-dev-shm-usage"]},
        },
    }
    cfg.write_text("module.exports = " + json.dumps(settings))
    return subprocess.run(
        [WEB / "node_modules/.bin/playwright", "test", "--config", cfg],
        env=dict(os.environ, E2E_EMAIL="admin@demo.lab", E2E_PASSWORD="admin123"),
        cwd=WEB,
    ).returncode


def studio(root, browser, *, linked_only=False):
    # Use the repository's isolated demo viewer and real access/refresh lifecycle.
    body = urllib.parse.urlencode({"username": "viewer@demo.lab", "password": "view123"})
    endpoint = root + "/api/v1/lims/auth/"
    with urllib.request.urlopen(endpoint + "login", body.encode(), timeout=60) as r:
        tokens = json.load(r)
    headers = {"Authorization": "Bearer " + tokens["access_token"]}
    with urllib.request.urlopen(
        urllib.request.Request(endpoint + "me", headers=headers), timeout=60
    ) as r:
        user = json.load(r)
    with sync_playwright() as p:
        web = p.chromium.launch(executable_path=str(browser), args=["--disable-dev-shm-usage"])
        try:
            reports = []
            if not linked_only:
                exercise(
                    web, root + "/dashboard/research", user, tokens, capture=[], reports=reports
                )
            from research.tests.test_graph_browser import check

            # Use an actual viewer session through the packaged dashboard proxy.
            # This exercises a formula outside the portable data with Alexandria mounted.
            page = web.new_page(viewport={"width": 1360, "height": 920}, accept_downloads=True)
            page.add_init_script(
                "if(location.origin==="
                + json.dumps(root)
                + ") {"
                + "localStorage.setItem('auth_tokens',"
                + json.dumps(json.dumps(tokens))
                + ");"
                + "localStorage.setItem('auth_user',"
                + json.dumps(json.dumps(user))
                + ")}"
            )
            try:
                check(page, root + "/dashboard/research", mounted=True)
            finally:
                page.close()
        finally:
            web.close()
    return reports


def pool_reuse(application_db):
    """Commit, re-checkout and rollback on one disposable Postgres connection."""
    from contextlib import closing
    from types import SimpleNamespace
    from unittest.mock import patch
    from uuid import uuid4

    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker
    from services.shared.db import deps
    from services.shared.tenancy.session import TENANT_GUC

    if "@127.0.0.1:" not in application_db:
        raise ValueError("Require a loopback database")
    engine = create_engine(application_db, pool_size=1, max_overflow=0, pool_timeout=3)
    query = text("SELECT pg_backend_pid(), current_setting(:guc, true)").bindparams(guc=TENANT_GUC)
    try:
        factory = sessionmaker(bind=engine)
        with patch.object(deps, "SessionLocal", factory):
            for i in range(2):
                user = SimpleNamespace(id=uuid4(), organization_id=uuid4())
                with closing(deps.get_tenant_db(user)) as session:
                    db = next(session)
                    pid, tenant = db.execute(query).one()
                    assert tenant == str(user.organization_id)
                    db.commit()
                    with engine.connect() as bare:
                        other, empty = bare.execute(query).one()
                        assert pid == other and not empty
                    assert db.execute(query).one() == (pid, tenant)
                    db.rollback()
                    assert db.execute(query).one() == (pid, tenant)
                with engine.connect() as bare:
                    assert not bare.execute(query).one()[1]
    finally:
        engine.dispose()
    print("OK pooled organization scope across commit, rollback and unscoped reuse", flush=True)


def verify(args):
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        work = Path(tmp)
        bundle = packaged_web(work)
        postgres = stack.enter_context(local_database(tmp, port()))
        redis = stack.enter_context(cache(work, args.redis))
        password = secrets.token_hex(24)
        env = dict(
            os.environ,
            DATABASE_URL=postgres,
            SPECTRA_APP_DB_PASSWORD=password,
            REDIS_URL=redis,
            JWT_SECRET=secrets.token_hex(32),
            TESTING="true",
            ENVIRONMENT="test",
            SIMULATION_MODE="true",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            SPECTRA_ALEXANDRIA_DB=str(args.db),
            NEXT_TELEMETRY_DISABLED="1",
        )
        # Never inherit an owner's migration connection from a developer shell.
        env.pop("ALEMBIC_DATABASE_URL", None)
        migration = dict(env, ALEMBIC_DATABASE_URL=postgres)
        migration.pop("DATABASE_URL")
        replicas = 2 if args.parallel_migrations else 1
        with ExitStack() as migrations:
            children = [
                migrations.enter_context(
                    subprocess.Popen(["alembic", "upgrade", "head"], cwd=ROOT, env=migration)
                )
                for _ in range(replicas)
            ]
            codes = [child.wait() for child in children]
            if any(codes):
                raise RuntimeError(f"Migration replica exit codes {codes}")
        subprocess.run(["alembic", "check"], cwd=ROOT, env=migration, check=True)
        subprocess.run(
            [sys.executable, "seed_demo.py"],
            cwd=ROOT,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        env["DATABASE_URL"] = (
            f"postgresql+psycopg://spectra_app:{password}@" + postgres.split("@")[-1]
        )
        env.pop("SPECTRA_APP_DB_PASSWORD")
        pool_reuse(env["DATABASE_URL"])
        for service, key in (
            ("lims", "LIMS_INTERNAL_URL"),
            ("process_control", "PC_INTERNAL_URL"),
            ("analysis", "ANALYSIS_INTERNAL_URL"),
        ):
            n = port()
            env[key] = f"http://127.0.0.1:{n}"
            folder = ROOT / "services" / service
            launched = dict(
                env,
                PYTHONPATH=os.pathsep.join([str(folder), str(ROOT), str(ROOT / "services/shared")]),
            )
            app = "services.lims.app.main:app" if service == "lims" else "app.main:app"
            stack.enter_context(
                server(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        app,
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(n),
                        "--log-level",
                        "warning",
                    ],
                    ROOT,
                    env[key] + "/health",
                    launched,
                )
            )
            with urllib.request.urlopen(env[key] + "/health", timeout=60) as result:
                assert result.status == 200
            if service == "analysis":
                with urllib.request.urlopen(env[key] + "/ready", timeout=90) as response:
                    assert json.load(response)["status"] == "ready"
                print("OK analysis readiness including required research mounts", flush=True)
            print("Ready", service, flush=True)
        web = port()
        root = f"http://127.0.0.1:{web}"
        config = {
            k: v
            for k, v in env.items()
            if k.endswith("_INTERNAL_URL")
            or k in ("PATH", "NEXT_TELEMETRY_DISABLED", "LD_LIBRARY_PATH")
        }
        stack.enter_context(
            server(
                ["node", "server.js"],
                bundle,
                root + "/login",
                dict(config, PORT=str(web), HOSTNAME="127.0.0.1"),
            )
        )
        # The app protects logins with a five-per-minute window. The
        # repository's web specs use all five, so run the viewer first.
        reports = []
        if not args.pages_only and not args.studio_only and not args.linked_only:
            from research.tests.cvd_application import verify_deposition

            verify_deposition(
                root,
                postgres,
                args.browser,
                analysis=env["ANALYSIS_INTERNAL_URL"],
                ui=not args.records_only,
            )
        if args.records_only or args.cvd_only:
            return
        if not args.pages_only:
            os.environ["PC_INTERNAL_URL"] = env["PC_INTERNAL_URL"]
            login_window = time.monotonic()
            reports = studio(root, args.browser, linked_only=args.linked_only)
            if args.linked_only:
                return
            if not args.studio_only:
                # Use the entire minute before the five login tests below.
                # The viewer exercises can take less than a minute on fast hosts.
                time.sleep(max(0.0, login_window + 65 - time.monotonic()))
        code = 0 if args.studio_only else run_pages(root, work, args.browser)
    if reports:
        from research.tests.replay_downloads import replay

        replay(reports)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--browser", type=Path, required=True)
    p.add_argument("--redis", default="redis-server")
    p.add_argument("--parallel-migrations", action="store_true")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--pages-only", action="store_true")
    scope.add_argument("--studio-only", action="store_true")
    scope.add_argument("--records-only", action="store_true")
    scope.add_argument("--cvd-only", action="store_true")
    scope.add_argument("--linked-only", action="store_true")
    args = p.parse_args()
    args.db = args.db.resolve(strict=True)
    args.browser = args.browser.resolve(strict=True)
    args.redis = shutil.which(args.redis)
    if args.redis is None:
        p.error("Supply a local redis-server executable")
    args.redis = str(Path(args.redis).absolute())
    verify(args)
