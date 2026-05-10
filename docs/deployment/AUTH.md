# Authentication & SSO setup

**Status:** Authored Session 4.1 (2026-05-09). Authoritative for both local dev and production.

SPECTRA-Lab supports two authentication modes, controlled by `OIDC_ENABLED`:

- **Dev mode** (`OIDC_ENABLED=false`, default): local username/password via `/api/auth/login`. Demo credentials are seeded; the JWT is signed with `JWT_SECRET` (HS256). Use this for tests, local development, and CI.
- **Production OIDC mode** (`OIDC_ENABLED=true`): the user is redirected to an external OIDC provider (Keycloak by default, but any RFC-7591 IdP works). After successful authentication and code exchange, a User row is upserted, the user's IdP groups are mapped to a SPECTRA role, and a SPECTRA-local JWT is minted.

## Environment variables

| Variable | Required when OIDC_ENABLED=true | Description |
|---|---|---|
| `OIDC_ENABLED` | always | `true` enables OIDC mode; `false` (default) keeps dev mode |
| `OIDC_ISSUER` | yes | e.g. `https://keycloak.example.com/realms/spectra` |
| `OIDC_CLIENT_ID` | yes | client_id registered with the IdP |
| `OIDC_CLIENT_SECRET` | yes | client_secret registered with the IdP (confidential clients) |
| `OIDC_REDIRECT_URI` | yes | e.g. `https://api.example.com/auth/callback` |
| `OIDC_JWKS_URL` | yes | discovered automatically; only set if the IdP doesn't expose `.well-known` |
| `OIDC_GROUPS_CLAIM` | optional | id_token claim that lists groups (default: `groups`) |
| `OIDC_GROUPS_TO_ROLES` | optional | JSON map of IdP group names → SPECTRA roles |
| `OIDC_DEFAULT_ROLE` | optional | role assigned to users with no matching group (default: `viewer`) |
| `OIDC_DEFAULT_ORG_ID` | yes | UUID of the SPECTRA Organization that OIDC users belong to (single-tenant for now; Phase 4.3 makes this multi-tenant) |
| `APP_REDIRECT_URL` | optional | where `/auth/callback` redirects after success (default: `http://localhost:3012`) |
| `APP_LOGOUT_REDIRECT_URL` | optional | where `/auth/logout` ends up after IdP logout (default: same as APP_REDIRECT_URL) |
| `JWT_SECRET` | always | also used as the SessionMiddleware signing key |

## Local Keycloak setup

The repo's `docker-compose.yml` includes a Keycloak service behind the `auth` profile. Bring it up:

```bash
COMPOSE_PROFILES=auth docker compose up -d keycloak
```

This starts Keycloak on `http://localhost:8080` with admin credentials `admin` / `admin`. Default config uses an in-memory H2 database — fine for development, lost on container restart.

Then in the Keycloak admin console:

1. Create a realm — e.g. `spectra`.
2. Inside the realm, create a client:
   - Client ID: `spectra-backend`
   - Client authentication: ON (confidential)
   - Authentication flow: Standard flow (authorization code), Direct access grants
   - Valid redirect URIs: `http://localhost:8001/auth/callback`, `http://localhost:8002/auth/callback`
   - Web origins: `http://localhost:8001`, `http://localhost:8002`, `http://localhost:3012`
3. Note the client secret from the Credentials tab.
4. Create groups: `spectra-admin`, `spectra-pi`, `spectra-engineer`, `spectra-technician`, `spectra-viewer`.
5. Add a Group Mappings client scope so the `groups` claim makes it into id_tokens:
   - In the realm, create a client scope `groups` (type: Default).
   - Add a Mapper of type `Group Membership` with token claim name `groups`, full path OFF.
   - Assign the `groups` scope to the `spectra-backend` client.
6. Create a test user, set a password, add them to one of the groups.
7. Set the env vars in your shell or `.env`:
   ```bash
   export OIDC_ENABLED=true
   export OIDC_ISSUER=http://localhost:8080/realms/spectra
   export OIDC_CLIENT_ID=spectra-backend
   export OIDC_CLIENT_SECRET=<paste from step 3>
   export OIDC_REDIRECT_URI=http://localhost:8002/auth/callback
   export OIDC_DEFAULT_ORG_ID=<UUID of your test Organization row in the spectra DB>
   ```
8. Restart the lims (or analysis) service and visit `http://localhost:8002/auth/login`. You should be redirected to Keycloak, sign in, and bounce back with `#access_token=...`.

## Endpoints

The OIDC router (`services/shared/auth/oidc_routes.py`) exposes:

| Method + Path | Behavior |
|---|---|
| `GET /auth/status` | Returns `{oidc_enabled: bool, issuer: str | null}` — for clients to know whether to show "Login with SSO" |
| `GET /auth/login?redirect_to=<url>` | 302 to IdP authorization endpoint |
| `GET /auth/callback?code=...&state=...` | Code exchange → user upsert → 302 to app with token in URL fragment |
| `GET /auth/logout?post_logout_redirect_uri=<url>` | Clears session + 302 to IdP end_session_endpoint |

The dev-mode `/api/auth/login` endpoint stays mounted alongside — both modes coexist so tests can keep using the password flow.

## Group → role mapping

Default mapping (override via `OIDC_GROUPS_TO_ROLES` env, JSON):

```json
{
  "spectra-admin": "admin",
  "spectra-pi": "pi",
  "spectra-engineer": "engineer",
  "spectra-technician": "technician",
  "spectra-viewer": "viewer"
}
```

Users with no matching group get `OIDC_DEFAULT_ROLE` (default: `viewer`). Users with multiple matching groups get the highest-privilege role (admin > pi > engineer > technician > viewer).

## Multi-tenancy

Currently single-tenant: `OIDC_DEFAULT_ORG_ID` controls which Organization OIDC-authenticated users belong to. Phase 4.3 will introduce IdP-side organization claims to support multi-tenant deployments where one Keycloak realm fronts multiple SPECTRA orgs.

## Production hardening checklist

For production rollout:

- [ ] Run Keycloak with `start --optimized` and proper TLS termination, not `start-dev`.
- [ ] Back Keycloak with a dedicated Postgres database (not in-memory H2).
- [ ] Set `https_only=True` on `SessionMiddleware` (handled automatically when `ENVIRONMENT=production`).
- [ ] Move `OIDC_CLIENT_SECRET` to a real secrets manager (Phase 4.4 — Sealed Secrets / External Secrets Operator).
- [ ] Add a CI check that production env files have `OIDC_ENABLED=true`.
- [ ] Audit the IdP-side group → role mapping with the security team.
- [ ] Tighten `same_site="strict"` on the session cookie if cross-origin is not required.
- [ ] Switch the access-token-handoff from URL fragment to HttpOnly cookie when the frontend is ready (current fragment-based flow is SPA-friendly but susceptible to URL leak in browser history / referrer headers).

## Token validation in services

`services/shared/auth/jwt.py:decode_token` automatically dispatches to:
- `decode_dev_token` (HS256 with `JWT_SECRET`) when `OIDC_ENABLED=false`
- `decode_oidc_token` (RS256 with JWKS) when `OIDC_ENABLED=true`

So existing FastAPI dependency-injected auth code (`Depends(get_current_user)`) works unchanged in both modes — only the issuance path differs.

## Sessions

The OIDC login flow stores `state` and `nonce` in a server-signed session cookie. The session middleware is mounted in `services/lims/app/main.py` and `services/analysis/app/main.py`. Cookie signing key is `JWT_SECRET` — same secret rotates with the rest of the auth stack.

## Troubleshooting

**`OIDC discovery failed at .../.well-known/openid-configuration`**
:  `OIDC_ISSUER` is wrong or the IdP isn't reachable from the API service. For Keycloak, the issuer must include the realm: `http://localhost:8080/realms/spectra`, not just `http://localhost:8080`.

**`State parameter mismatch (possible CSRF)`**
:  The session cookie was lost between `/auth/login` and `/auth/callback`. Check that `SessionMiddleware` is mounted, the cookie isn't blocked by `SameSite` policies, and the user isn't using a browser that strips third-party cookies aggressively (try a different browser).

**`Nonce mismatch (possible replay)`**
:  The id_token's `nonce` claim doesn't match what we sent on `/auth/login`. Usually means session state was clobbered between the two requests. Same fix as above.

**`OIDC_DEFAULT_ORG_ID not configured`**
:  You enabled OIDC but didn't set the env var. Required during single-tenant Phase 4.1 setup. Multi-tenant org mapping is Phase 4.3.

**`User has no SPECTRA group; defaulting to viewer`**
:  IdP-side, the user isn't in any of the groups listed in `OIDC_GROUPS_TO_ROLES`. Either add them to one in Keycloak, or set `OIDC_DEFAULT_ROLE=engineer` (etc.) to grant a higher default. Don't elevate the default to `admin` — that defeats the purpose of group-based access.
