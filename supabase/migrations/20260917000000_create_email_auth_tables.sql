-- CCare email-auth persistence. Apply this migration with `supabase db push`
-- after linking the Supabase project, rather than editing the production schema
-- manually.

create extension if not exists pgcrypto;

create table public.users (
    id uuid primary key default gen_random_uuid(),
    email text not null unique,
    created_at timestamptz not null default now(),
    last_login_at timestamptz,
    constraint users_email_normalized check (email = lower(btrim(email)))
);

comment on table public.users is
    'CCare application accounts. Authentication is currently email-code based.';
comment on column public.users.email is
    'Normalized lowercase account email address.';

create table public.verification_codes (
    id uuid primary key default gen_random_uuid(),
    challenge_id text not null unique,
    email text not null,
    code_digest text not null,
    expires_at timestamptz not null,
    attempts_remaining smallint not null default 5,
    created_at timestamptz not null default now(),
    consumed_at timestamptz,
    constraint verification_codes_email_normalized check (email = lower(btrim(email))),
    constraint verification_codes_digest_sha256 check (code_digest ~ '^[0-9a-f]{64}$'),
    constraint verification_codes_attempts_nonnegative check (attempts_remaining >= 0)
);

comment on table public.verification_codes is
    'Short-lived login challenges. Only an HMAC-SHA256 digest is stored; never store the one-time code itself.';

create index verification_codes_email_created_at_idx
    on public.verification_codes (email, created_at desc);

create index verification_codes_expiry_idx
    on public.verification_codes (expires_at)
    where consumed_at is null;

-- The Streamlit backend will access these tables with the server-only service
-- role in the next implementation step. Browser clients must have no direct
-- access to authentication challenges or account emails.
alter table public.users enable row level security;
alter table public.verification_codes enable row level security;

revoke all on table public.users from anon, authenticated;
revoke all on table public.verification_codes from anon, authenticated;
grant select, insert, update, delete on table public.users to service_role;
grant select, insert, update, delete on table public.verification_codes to service_role;
