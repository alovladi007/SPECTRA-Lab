# Keycloak (dev SSO) — Phase 6.6

`realm-spectra.json` is a **development** realm auto-imported when the
`auth` compose profile starts Keycloak:

```bash
KEYCLOAK_ADMIN_PASSWORD=<pick one> docker compose --profile auth up -d keycloak
```

It provisions:

- realm `spectra`
- confidential client `spectra-backend` with the callback
  `http://localhost:8002/auth/callback` and a `groups` claim mapper
- groups `spectra-{admin,pi,engineer,technician,viewer}` — mapped to
  platform roles by `services/shared/auth/oidc.py` (`OIDC_GROUPS_TO_ROLES`)
- demo user `sso.demo@spectra.lab` / `ssodemo123` in `spectra-engineer`

Enable SSO on the backend by setting (see `.env.example`, "Auth — OIDC"):

```
OIDC_ENABLED=true
OIDC_ISSUER=http://localhost:8080/realms/spectra
OIDC_CLIENT_ID=spectra-backend
OIDC_CLIENT_SECRET=spectra-dev-oidc-secret-change-in-production
OIDC_REDIRECT_URI=http://localhost:8002/auth/callback
OIDC_JWKS_URL=http://localhost:8080/realms/spectra/protocol/openid-connect/certs
OIDC_DEFAULT_ORG_ID=<your org uuid>
APP_REDIRECT_URL=http://localhost:3011/auth/callback
```

Flow: browser → LIMS `/auth/login` → Keycloak → LIMS `/auth/callback`
(validates the RS256 id_token against JWKS, upserts the user, mints the
platform's own HS256 token pair) → web `/auth/callback` page (stores the
pair, loads the dashboard). Password login keeps working alongside SSO.

**This realm is for local development only.** It contains a fixed client
secret and a demo password, exactly like `seed_demo.py`'s demo users. Do
not import it into a production Keycloak; provision production realms
with real secrets and your IdP's user federation instead.
