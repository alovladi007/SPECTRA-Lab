-- Post-restore only. Run with psql -X -v restore_database=EXPECTED_NAME
-- as the migration owner in a dedicated, offline recovery database.
-- This script never creates a login, changes a role or turns off RLS.
\set ON_ERROR_STOP on
BEGIN;
SET LOCAL search_path = pg_catalog;
SELECT set_config('spectra.restore_database', :'restore_database', true);

DO $recovery$
DECLARE
    app pg_roles%ROWTYPE;
    obj record;
    owner_oid oid := (SELECT oid FROM pg_roles WHERE rolname = current_user);
BEGIN
    IF current_database() IS DISTINCT FROM current_setting('spectra.restore_database')
       OR current_database() IN ('postgres', 'template0', 'template1') THEN
        RAISE EXCEPTION 'Unexpected recovery database %', current_database();
    END IF;
    IF owner_oid <> (SELECT datdba FROM pg_database WHERE datname = current_database()) THEN
        RAISE EXCEPTION 'Run as the owner of the dedicated recovery database';
    END IF;
    SELECT * INTO app FROM pg_roles WHERE rolname = 'spectra_app';
    IF NOT FOUND OR NOT app.rolcanlogin OR app.rolsuper OR app.rolbypassrls
       OR app.rolcreatedb OR app.rolcreaterole OR app.rolreplication
       OR EXISTS (SELECT 1 FROM pg_auth_members WHERE member = app.oid) THEN
        RAISE EXCEPTION 'Provision a restricted spectra_app login without role memberships first';
    END IF;
    IF current_user = app.rolname
       OR has_database_privilege(app.oid, current_database(), 'CREATE')
       OR has_schema_privilege(app.oid, 'public', 'CREATE') THEN
        RAISE EXCEPTION 'spectra_app must be separate from the owner and lack CREATE privileges';
    END IF;
    IF to_regclass('public.samples') IS NULL
       OR NOT EXISTS (SELECT 1 FROM public.alembic_version WHERE version_num <> '') THEN
        RAISE EXCEPTION 'Expected the restored SPECTRA schema and migration history';
    END IF;
    IF has_table_privilege(app.oid, 'public.alembic_version', 'INSERT, UPDATE, DELETE, TRUNCATE') THEN
        RAISE EXCEPTION 'Review pre-existing access to migration metadata';
    END IF;

    -- The backup excludes ownership and ACLs. A different migration role would
    -- set ineffective default privileges for the next migration.
    FOR obj IN
        SELECT c.oid, c.relname, c.relkind, c.relowner, c.relrowsecurity, c.relforcerowsecurity
        FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace
          AND c.relkind IN ('r', 'p', 'S')
          AND NOT EXISTS (
              SELECT 1 FROM pg_depend d
              WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid AND d.deptype = 'e'
          )
        ORDER BY c.relname
    LOOP
        IF obj.relowner <> owner_oid THEN
            RAISE EXCEPTION 'Expected the migration owner of public.%', obj.relname;
        END IF;
        IF obj.relname = 'alembic_version' THEN
            CONTINUE;
        END IF;
        IF obj.relkind = 'S' THEN
            EXECUTE format('GRANT USAGE, SELECT ON SEQUENCE public.%I TO spectra_app', obj.relname);
            CONTINUE;
        END IF;
        -- These are the three non-RLS application tables at migration 0025.
        -- Other tables must retain the tenant policy from the trusted dump.
        IF obj.relname NOT IN ('organizations', 'implant_telemetry', 'rtp_telemetry')
           AND (NOT obj.relrowsecurity OR NOT obj.relforcerowsecurity OR NOT EXISTS (
               SELECT 1 FROM pg_policy WHERE polrelid = obj.oid AND polname = 'tenant_isolation'
           )) THEN
            RAISE EXCEPTION 'Review missing forced tenant policy on public.%', obj.relname;
        END IF;
        EXECUTE format(
            'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.%I TO spectra_app', obj.relname
        );
    END LOOP;
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO spectra_app', current_database());
END
$recovery$;

GRANT USAGE ON SCHEMA public TO spectra_app;
-- Reestablish migration 0019 defaults for this owner in this schema alone.
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO spectra_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO spectra_app;
COMMIT;
