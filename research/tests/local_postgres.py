"""Optional, isolated loopback PostgreSQL service for browser tests."""

import os
import secrets
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def local_database(work, port):
    folder = Path(work)
    binpath = os.environ.get("SPECTRA_TEST_PG_BIN")
    if binpath:
        root = Path(binpath)
    elif shutil.which("initdb"):
        root = Path(shutil.which("initdb")).resolve().parent
    else:
        import pgserver

        root = Path(pgserver.__file__).resolve().parent / "pginstall/bin"
    directory = folder / "cluster"
    secret = secrets.token_hex(24)
    pw = folder / "secret"
    pw.write_text(secret + "\n")
    pw.chmod(0o600)
    subprocess.run(
        [
            str(root / "initdb"),
            "-D",
            str(directory),
            "-U",
            "spectra_test",
            "--pwfile=" + str(pw),
            "-A",
            "scram-sha-256",
            "--no-locale",
            "--encoding=UTF8",
        ],
        check=True,
    )
    pw.unlink()
    with (directory / "postgresql.conf").open("a") as out:
        out.write("\nlisten_addresses = '127.0.0.1'\nunix_socket_directories = ''\n")
        out.write(f"port = {port}\nshared_buffers = '16MB'\nmax_connections = 20\n")
    command = [str(root / "pg_ctl"), "-w", "-D", str(directory)]
    logfile = folder / "pg.log"
    try:
        subprocess.run(command + ["-l", str(logfile), "start"], check=True)
    except subprocess.CalledProcessError:
        if logfile.exists():
            print(logfile.read_text()[-1200:])
        raise
    try:
        yield f"postgresql+psycopg://spectra_test:{secret}@127.0.0.1:{port}/postgres"
    finally:
        subprocess.run(command + ["-m", "fast", "stop"], check=True)
