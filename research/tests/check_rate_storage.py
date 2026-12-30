"""Check shared quotas using two FastAPI instances and an isolated Redis on loopback."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from slowapi.errors import RateLimitExceeded

from research.tests.verify_application import cache
from services.shared.middleware.rate_limit import build_limiter, rate_limit_exception_handler


def replica():
    app = FastAPI()
    limiter = build_limiter()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)

    @app.get("/read")
    @limiter.limit("2/minute")
    async def read(request: Request):
        return JSONResponse({"ok": True})

    return TestClient(app)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis", default="redis-server")
    args = parser.parse_args()
    binary = shutil.which(args.redis)
    if not binary or not __debug__:
        parser.error("Requires a local redis-server executable and Python assertions")
    with TemporaryDirectory() as tmp, cache(Path(tmp), Path(binary).absolute()) as url:
        with patch.dict(os.environ, REDIS_URL=url, SPECTRA_RATE_LIMIT_STORE="redis"):
            with replica() as first, replica() as second:
                assert first.get("/read").status_code == 200
                assert second.get("/read").status_code == 200
                for app in (first, second):
                    response = app.get("/read")
                    assert response.status_code == 429
                    assert int(response.headers["retry-after"]) > 0
    print("PASS two API instances shared one Redis quota and returned 429 with retry timing")


if __name__ == "__main__":
    main()
