"""Exercise the production backup and restore scripts in a disposable PostgreSQL 17 cluster.

Set SPECTRA_TEST_PG_BIN to the PostgreSQL 17 bin directory and run
python -m research.tests.check_backup_recovery as a non-root user.
Only the aws command is replaced. This test never accepts an external database URL.
"""

from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading

from research.tests.local_postgres import local_database

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
BACKUP = SCRIPTS / "backup_postgres.sh"
RESTORE = SCRIPTS / "restore_postgres.sh"
GRANTS = SCRIPTS / "restore_app_grants.sql"
RED = "00000000-0000-0000-0000-000000000001"
BLUE = "00000000-0000-0000-0000-000000000002"

# Only implement the uploads and downloads used by the two real scripts.
LOCAL_AWS = """#!/bin/bash
set -euo pipefail
[[ "$1" == s3 && "$2" == cp ]]
if [[ "$3" == s3://fixture/* ]]; then
    src="$OBJECTS/${3#s3://fixture/}"
    if [[ "$4" == - ]]; then cat -- "$src"; else cp -- "$src" "$4"; fi
else
    [[ "$4" == s3://fixture/* && "$5" == --content-type ]]
    printf '%s\\n' "$6" >> "$OBJECTS/uploads"
    [[ "$6" != "${FAIL_UPLOAD:-}" ]] || exit 71
    dest="$OBJECTS/${4#s3://fixture/}"
    mkdir -p -- "$(dirname "$dest")"
    cp -- "$3" "$dest"
fi
"""

FIXTURE = rf"""
CREATE TABLE alembic_version (version_num varchar(32) PRIMARY KEY);
INSERT INTO alembic_version VALUES ('test-fixture');
CREATE TABLE samples (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id uuid NOT NULL,
    note text
);
INSERT INTO samples (organization_id, note) VALUES
    ('{RED}', E'α\nsecond line'),
    ('{BLUE}', NULL),
    ('{RED}', 'O''Brien'),
    ('{BLUE}', E'tab\tβ');
ALTER TABLE samples ENABLE ROW LEVEL SECURITY;
ALTER TABLE samples FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON samples
    USING (organization_id::text = current_setting('spectra.current_org_id', true))
    WITH CHECK (organization_id::text = current_setting('spectra.current_org_id', true));
GRANT SELECT ON samples, samples_id_seq, alembic_version TO fixture_backup;
GRANT SELECT ON samples TO spectra_app;
"""


@contextmanager
def metric_receiver():
    """Observe actual curl requests and their bodies on loopback."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(202)
            self.end_headers()

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


def run(argv, env, *, sql=None, fail=False):
    proc = subprocess.run(
        argv, env=env, input=sql, text=True, encoding="utf8", capture_output=True, timeout=30
    )
    if (proc.returncode != 0) != fail:
        # Never log database URLs or the credentials in argument vectors.
        raise AssertionError(f"{Path(argv[0]).name} returned {proc.returncode}: {proc.stderr}")
    return proc


def exercise(work, port, admin, gateway, metrics):
    pg = Path(os.environ["SPECTRA_TEST_PG_BIN"]).resolve()
    tools, objects = work / "bin", work / "objects"
    tools.mkdir()
    objects.mkdir()
    aws = tools / "aws"
    aws.write_text(LOCAL_AWS)
    aws.chmod(0o700)
    # No inherited credentials, proxies, shell profiles, libpq options or service URLs.
    env = {
        "PATH": f"{tools}:{pg}:/usr/bin:/bin",
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "HOME": str(work),
        "TMPDIR": str(work),
        "LC_ALL": "C",
        "PGCLIENTENCODING": "UTF8",
        "PGCONNECT_TIMEOUT": "5",
        "BACKUP_BUCKET": "fixture",
        "OBJECTS": str(objects),
    }
    for program in ("pg_dump", "psql"):
        version = run([pg / program, "--version"], env).stdout
        assert version.startswith(f"{program} (PostgreSQL) 17."), version

    def sql(url, statement, *, fail=False):
        proc = run(
            [pg / "psql", "-X", "-qAtw", "-v", "ON_ERROR_STOP=1", url],
            env,
            sql=statement,
            fail=fail,
        )
        return (proc.stderr if fail else proc.stdout).strip()

    def scoped(login, tenant, statement, *, fail=False):
        return sql(
            login,
            f"BEGIN; SET LOCAL spectra.current_org_id = '{tenant}'; {statement}; ROLLBACK;",
            fail=fail,
        )

    password = secrets.token_hex(24)
    admin = admin.replace("postgresql+psycopg://", "postgresql://", 1)
    assert admin.endswith(f"@127.0.0.1:{port}/postgres")
    source = admin.rsplit("/", 1)[0] + "/fixture_source"
    target = admin.rsplit("/", 1)[0] + "/fixture_restored"
    url = f"postgresql://fixture_backup:{password}@127.0.0.1:{port}/fixture_source"
    app_password = secrets.token_hex(24)
    login = f"postgresql://spectra_app:{app_password}@127.0.0.1:{port}"
    source_app, target_app = login + "/fixture_source", login + "/fixture_restored"
    sql(
        admin,
        f"""
        CREATE ROLE fixture_backup LOGIN NOSUPERUSER BYPASSRLS PASSWORD '{password}';
        CREATE ROLE spectra_app LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE
            NOREPLICATION PASSWORD '{app_password}';
        CREATE DATABASE fixture_source;
    """,
    )
    sql(source, FIXTURE)
    privileges = sql(
        url,
        """
        SELECT rolsuper, rolbypassrls, has_table_privilege('samples', 'SELECT'),
               has_table_privilege('samples', 'INSERT')
        FROM pg_roles WHERE rolname = current_user;
        """,
    )
    assert privileges == "f|t|t|f"

    def check_tenants(database, application):
        flags = "SELECT relrowsecurity, relforcerowsecurity FROM pg_class"
        assert sql(database, flags + " WHERE oid = 'samples'::regclass;") == "t|t"
        query = "SELECT json_agg(samples ORDER BY id) FROM samples;"
        rows = json.loads(sql(database, query))
        assert len(rows) == 4
        assert sql(application, "SELECT count(*) FROM samples;") == "0"
        for tenant in (RED, BLUE):
            own = [row for row in rows if row["organization_id"] == tenant]
            assert len(own) == 2
            assert json.loads(scoped(application, tenant, query)) == own
        return rows

    original = check_tenants(source, source_app)
    backup = dict(env, DATABASE_URL=url, PUSHGATEWAY_URL=gateway)
    uploads = objects / "uploads"
    pointer = objects / "postgres/last_success.txt"
    assert "[backup] complete:" in run([BACKUP], backup).stdout
    success = pointer.read_bytes()
    fields = dict(line.split("=", 1) for line in success.decode().splitlines())
    archive = objects / fields["key"]
    assert archive.is_relative_to(objects / "postgres") and archive.name.endswith(".sql.gz")
    assert int(fields["bytes"]) == archive.stat().st_size > 0
    assert uploads.read_text().splitlines() == ["application/gzip", "text/plain"]
    assert len(metrics) == 1
    path, body = metrics[0]
    assert path == "/metrics/job/spectra_backup/target/postgres"
    values = dict(line.split() for line in body.decode().splitlines() if not line.startswith("#"))
    assert int(values["backup_last_success_timestamp_seconds"]) >= int(fields["unix"]) > 0
    assert values["backup_size_bytes"] == fields["bytes"]

    # A SELECT grant alone cannot dump a forced-RLS table. Exercise the real
    # pg_dump failure through gzip, then interrupt each copy separately.
    sql(admin, "ALTER ROLE fixture_backup NOBYPASSRLS;")
    assert sql(url, "SELECT count(*) FROM samples;") == "0"
    failed = run([BACKUP], backup, fail=True)
    assert "pg_dump: error:" in failed.stderr and "row-level security" in failed.stderr
    assert "[backup] complete:" not in failed.stdout
    assert uploads.read_text().splitlines() == ["application/gzip", "text/plain"]
    assert list(objects.rglob("*.sql.gz")) == [archive]
    assert pointer.read_bytes() == success and len(metrics) == 1
    sql(admin, "ALTER ROLE fixture_backup BYPASSRLS;")
    for prefix, mime in (("bad_dump", "application/gzip"), ("bad_pointer", "text/plain")):
        failed = run([BACKUP], dict(backup, BACKUP_PREFIX=prefix, FAIL_UPLOAD=mime), fail=True)
        assert failed.returncode == 71 and "[backup] complete:" not in failed.stdout
        assert not (objects / prefix / "last_success.txt").exists()
        assert pointer.read_bytes() == success and len(metrics) == 1

    sql(admin, "CREATE DATABASE fixture_restored;")
    restore = dict(env, TARGET_DATABASE_URL=target)
    assert run([RESTORE], restore, fail=True).returncode == 2
    restore["ALLOW_DESTRUCTIVE"] = "yes"
    # A broken gzip trailer can still yield an entire SQL statement. A psql
    # transaction opened too early can commit that statement on end of input.
    damaged = gzip.compress(b"CREATE TABLE interrupted (i int);\n")[:-8]
    (objects / "truncated.sql.gz").write_bytes(damaged)
    failed = run([RESTORE], dict(restore, BACKUP_KEY="truncated.sql.gz"), fail=True)
    assert "[restore] complete" not in failed.stdout
    assert sql(target, "SELECT to_regclass('interrupted') IS NULL;") == "t"
    (objects / "empty.sql.gz").write_bytes(gzip.compress(b""))
    for key in ("empty.sql.gz", "missing.sql.gz"):
        failed = run([RESTORE], dict(restore, BACKUP_KEY=key), fail=True)
        assert "[restore] complete" not in failed.stdout
    # Prove the script stops on SQL errors and rolls back earlier statements.
    (objects / "bad.sql.gz").write_bytes(
        gzip.compress(b"CREATE TABLE stray (i int);\nSELECT 1/0;\n")
    )
    failed = run([RESTORE], dict(restore, BACKUP_KEY="bad.sql.gz"), fail=True)
    assert "division by zero" in failed.stderr and "[restore] complete" not in failed.stdout
    assert sql(target, "SELECT to_regclass('stray') IS NULL;") == "t"
    assert "[restore] complete" in run([RESTORE], restore).stdout
    assert not list(work.glob("spectra-restore.*"))

    # The cluster login survives this two-database drill, but --no-privileges
    # omits the database grants even though the schema revision was restored.
    def remediate(expected="fixture_restored", *, fail=False):
        return run(
            [pg / "psql", "-Xqw", "-v", f"restore_database={expected}", "-f", GRANTS, target],
            env,
            fail=fail,
        ).stderr

    read = "SELECT count(*) FROM samples"
    assert sql(target, "SELECT version_num FROM alembic_version;") == "test-fixture"
    assert "permission denied" in scoped(target_app, RED, read, fail=True)
    assert "Unexpected recovery database" in remediate("fixture_source", fail=True)
    sql(target, "GRANT CREATE ON SCHEMA public TO spectra_app;")
    assert "lack CREATE privileges" in remediate(fail=True)
    sql(target, "REVOKE CREATE ON SCHEMA public FROM spectra_app;")
    sql(target, "GRANT UPDATE ON alembic_version TO spectra_app;")
    assert "migration metadata" in remediate(fail=True)
    sql(target, "REVOKE UPDATE ON alembic_version FROM spectra_app;")
    # This table sorts after samples. A late failure must roll back earlier grants.
    sql(target, "CREATE TABLE zz_unprotected (organization_id uuid);")
    assert "missing forced tenant policy" in remediate(fail=True)
    assert "permission denied" in scoped(target_app, RED, read, fail=True)
    sql(target, "DROP TABLE zz_unprotected;")
    remediate()
    remediate()  # Rerunning should be harmless.
    assert check_tenants(target, target_app) == original

    access = sql(
        target_app,
        """
        SELECT current_user, rolsuper, rolbypassrls,
               has_schema_privilege('public', 'CREATE'),
               has_table_privilege('samples', 'TRUNCATE, TRIGGER, REFERENCES'),
               has_table_privilege('alembic_version', 'INSERT, UPDATE, DELETE'),
               has_sequence_privilege('samples_id_seq', 'USAGE'),
               has_sequence_privilege('samples_id_seq', 'UPDATE')
        FROM pg_roles WHERE rolname = current_user;
    """,
    )
    assert access == "spectra_app|f|f|f|f|f|t|f"
    insert = "INSERT INTO samples (organization_id) VALUES ('{}') RETURNING id"
    assert scoped(target_app, RED, insert.format(RED)) == "5"
    assert scoped(target_app, RED, "UPDATE samples SET note='ok' WHERE id=1 RETURNING note") == "ok"
    assert scoped(target_app, RED, "DELETE FROM samples WHERE id=1 RETURNING id") == "1"
    for own, other in ((RED, BLUE), (BLUE, RED)):
        for action in ("UPDATE samples SET note='forbidden'", "DELETE FROM samples"):
            statement = f"{action} WHERE organization_id='{other}' RETURNING id"
            assert scoped(target_app, own, statement) == ""
        assert "row-level security" in scoped(target_app, own, insert.format(other), fail=True)
        move = f"UPDATE samples SET organization_id='{other}'"
        assert "row-level security" in scoped(target_app, own, move, fail=True)

    # Exercise the migration owner's default grants on future objects.
    sql(
        target,
        """
        BEGIN;
        CREATE TABLE next_samples (id bigserial PRIMARY KEY, organization_id uuid);
        ALTER TABLE next_samples ENABLE ROW LEVEL SECURITY;
        ALTER TABLE next_samples FORCE ROW LEVEL SECURITY;
        CREATE POLICY tenant_isolation ON next_samples
            USING (organization_id::text = current_setting('spectra.current_org_id', true));
        COMMIT;
    """,
    )
    assert scoped(target_app, BLUE, insert.replace("samples", "next_samples").format(BLUE)) == "1"
    assert check_tenants(target, target_app) == original
    assert check_tenants(source, source_app) == original


def main():
    if not __debug__:
        raise SystemExit("This check requires Python assertions to be enabled")
    if not os.environ.get("SPECTRA_TEST_PG_BIN"):
        raise SystemExit("Set SPECTRA_TEST_PG_BIN to the PostgreSQL 17 bin directory")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="spectra-recovery-") as folder:
        with local_database(folder, port) as admin, metric_receiver() as (gateway, metrics):
            exercise(Path(folder), port, admin, gateway, metrics)
    print("PASS · PostgreSQL 17 · backup, restore, application grants and two RLS tenants")


if __name__ == "__main__":
    main()
