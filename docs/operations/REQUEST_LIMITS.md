# Request limits across replicas

The analysis, LIMS and process-control services use the shared SlowAPI configuration.
The configured limits apply to decorated endpoints. Registering a limiter on
an application does not add a quota to every route.

| Setting | Effect |
| --- | --- |
| `ENVIRONMENT=production` with a nonempty `REDIS_URL` | Uses Redis for shared rate counters by default |
| `SPECTRA_RATE_LIMIT_STORE=redis` | Requires a Redis or Redis TLS URL, even in development |
| `SPECTRA_RATE_LIMIT_STORE=memory` | Counters belong to one process and reset at restart |
| Nonproduction without an explicit store, or production without a configured Redis URL | Uses process-local counters |

For multiple application replicas, set the store to `redis` explicitly, supply
the same protected `REDIS_URL` to each replica and verify reachability before
cutover. The key prefix is `spectra:rate`. The counters share the configured
Redis database with the existing authentication features. Disabled access to
Redis or a failed connection can interrupt requests on limited routes. There
is no automatic fallback to a separate allowance on every replica.

Keep the login limit appropriate for the incoming network. Before sign-in,
the service uses the client address supplied by the ASGI server. A reverse
proxy can cause several clients to share one address. Configure trusted proxy
addresses at the server and verify the effective client address using a
controlled deployment. Avoid enabling arbitrary forwarded headers.

After the authentication dependency resolves an active account, it stores
the account UUID in request state. Protected endpoints using this dependency
and a rate decorator get a separate counter for each authenticated account.
Changing addresses does not create a second user quota. Unauthenticated
requests to optional endpoints use the client address.

The default login, callback and heavy-operation limits are 5, 10 and 10
requests per minute respectively. Use `RATE_LIMIT_LOGIN`,
`RATE_LIMIT_CALLBACK` and `RATE_LIMIT_HEAVY` to configure those decorators.
Collect the HTTP 429 response and Retry-After header at the caller. Avoid
looping on rejected requests.

## Local checks

Use the shared service dependencies and a local Redis executable. The
second command runs two FastAPI instances against a temporary, password-
protected server on loopback. Neither command needs an external Redis service.

```sh
python -m pytest -q -o addopts='' services/shared/tests/test_rate_subjects.py
python -m research.tests.check_rate_storage --redis /path/to/redis-server
```

This verifies the quota mechanism and account keying in isolation. Check the
actual proxy chain, replica configuration, failover policy and latency in
the target deployment.
