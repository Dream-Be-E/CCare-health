-- Account-owned health snapshots. Apply after the email-auth migrations.
-- Only the trusted server can select an email; a browser never calls these
-- RPCs with its own email. Never use a rotating device/pairing key as user_id.

create table public.user_health_state (
    user_id uuid primary key references public.users(id) on delete cascade,
    state jsonb not null default '{}'::jsonb,
    revision bigint not null default 1,
    updated_at timestamptz not null default now(),
    constraint user_health_state_object check (jsonb_typeof(state) = 'object'),
    constraint user_health_state_revision_positive check (revision > 0),
    constraint user_health_state_size check (
        octet_length(convert_to(state::text, 'UTF8')) <= 67108864
    )
);

comment on table public.user_health_state is
    'One account snapshot containing confirmed profile, intake drafts, completed reports and controlled JSON attachments. Updated only by revision-checked server RPC.';

alter table public.user_health_state enable row level security;
-- No client policies. Even the server performs writes through the CAS RPC;
-- security-definer functions own the table privileges they need.
revoke all on table public.user_health_state from public, anon, authenticated, service_role;

create or replace function public.load_health_state(p_email text)
returns table(state jsonb, revision bigint)
language plpgsql
security definer
set search_path = ''
as $$
declare
    v_email text := lower(btrim(p_email));
begin
    if v_email is null or v_email = '' or length(v_email) > 254 then
        raise exception using errcode = '22023', message = 'invalid account';
    end if;

    return query
    select coalesce(h.state, '{}'::jsonb), coalesce(h.revision, 0::bigint)
    from public.users as u
    left join public.user_health_state as h on h.user_id = u.id
    where u.email = v_email;

    -- Missing health data is an empty snapshot only for an existing verified
    -- account. Missing accounts must never be silently created or accepted.
    if not found then
        raise exception using errcode = 'P0002', message = 'verified account missing';
    end if;
end;
$$;

create or replace function public.save_health_state(
    p_email text,
    p_state jsonb,
    p_expected_revision bigint
)
returns table(status text, revision bigint)
language plpgsql
security definer
set search_path = ''
as $$
declare
    v_email text := lower(btrim(p_email));
    v_user_id uuid;
    v_revision bigint;
begin
    if v_email is null or v_email = '' or length(v_email) > 254
        or p_state is null or jsonb_typeof(p_state) <> 'object'
        or p_expected_revision is null or p_expected_revision < 0
        or p_expected_revision >= 9223372036854775807 then
        raise exception using errcode = '22023', message = 'invalid health state';
    end if;
    if octet_length(convert_to(p_state::text, 'UTF8')) > 67108864 then
        raise exception using errcode = '22001', message = 'health state too large';
    end if;

    -- Lock an existing parent row even before the first snapshot exists. This
    -- serializes first writes, later writes and concurrent account deletion.
    select u.id into v_user_id
    from public.users as u
    where u.email = v_email
    for update;
    if not found then
        raise exception using errcode = 'P0002', message = 'verified account missing';
    end if;

    select h.revision into v_revision
    from public.user_health_state as h
    where h.user_id = v_user_id;
    v_revision := coalesce(v_revision, 0);

    if v_revision <> p_expected_revision then
        return query select 'conflict'::text, v_revision;
        return;
    end if;

    insert into public.user_health_state as h (user_id, state, revision, updated_at)
    values (v_user_id, p_state, v_revision + 1, clock_timestamp())
    on conflict (user_id) do update
    set state = excluded.state,
        revision = excluded.revision,
        updated_at = excluded.updated_at;

    return query select 'saved'::text, v_revision + 1;
end;
$$;

revoke all on function public.load_health_state(text) from public, anon, authenticated;
revoke all on function public.save_health_state(text, jsonb, bigint) from public, anon, authenticated;
grant execute on function public.load_health_state(text) to service_role;
grant execute on function public.save_health_state(text, jsonb, bigint) to service_role;
