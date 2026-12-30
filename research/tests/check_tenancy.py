"""Run the PostgreSQL-only row isolation tests on a disposable cluster."""

import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from research.tests.local_postgres import local_database


def main():
    root = Path(__file__).resolve().parents[2]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with TemporaryDirectory() as folder, local_database(folder, port) as db:
        # Always create the temporary roles in the local cluster. Never use
        # a connection string supplied by the caller or the service .env.
        env = dict(
            os.environ,
            SPECTRA_APP_DB_PASSWORD=secrets.token_hex(24),
            JWT_SECRET=secrets.token_hex(32),
            ENVIRONMENT="test",
            SIMULATION_MODE="true",
            TESTING="true",
            REDIS_URL="",
            PYTEST_ADDOPTS="",
            PYTHONPATH=os.pathsep.join([str(root), str(root / "services/shared")]),
        )
        for key in ("ALEMBIC_DATABASE_URL", "DATABASE_URL", "APP_DATABASE_URL"):
            env.pop(key, None)
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=root,
            env=dict(env, ALEMBIC_DATABASE_URL=db),
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-o",
                "addopts=",
                "--tb=short",
                "services/shared/tests/test_tenancy.py",
                "-k",
                "test_rls_",
            ],
            cwd=root,
            env=dict(env, DATABASE_URL=db),
            check=True,
        )
        # Run the analysis tests in their own process using the restricted
        # application role for both fixtures and tenant-specific assertions.
        app_db = (
            f"postgresql+psycopg://spectra_app:{env['SPECTRA_APP_DB_PASSWORD']}@"
            + db.split("@", 1)[1]
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-o",
                "addopts=",
                "--tb=short",
                "services/analysis/tests/integration/test_tenant_isolation.py",
            ],
            cwd=root,
            env=dict(env, DATABASE_URL=app_db, APP_DATABASE_URL=app_db),
            check=True,
        )


if __name__ == "__main__":
    main()
