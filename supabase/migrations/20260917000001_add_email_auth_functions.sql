-- Atomically issue and consume email verification codes. These functions are
-- callable only by the server-side Supabase service role.

create or replace function public.issue_verification_code(
    p_email text,
    p_challenge_id text,
    p_code_digest text,
    p_expires_in_seconds integer,
    p_resend_cooldown_seconds integer,
    p_max_sends_per_hour integer,
    p_max_verify_attempts integer
)
returns table(status text, retry_after_seconds integer)
language plpgsql
security definer
set search_path = public
as $$
declare
    v_last_created_at timestamptz;
    v_send_count integer;
    v_remaining integer;
begin
    if p_email <> lower(btrim(p_email))
        or p_challenge_id = ''
        or p_code_digest !~ '^[0-9a-f]{64}$'
        or p_expires_in_seconds < 60
        or p_resend_cooldown_seconds < 10
        or p_max_sends_per_hour < 1
        or p_max_verify_attempts < 1 then
        raise exception 'invalid verification challenge';
    end if;

    perform pg_advisory_xact_lock(hashtextextended(p_email, 0));
    delete from public.verification_codes
    where expires_at < now() - interval '1 hour';

    select max(created_at) into v_last_created_at
    from public.verification_codes
    where email = p_email and created_at >= now() - interval '1 hour';

    if v_last_created_at is not null
        and v_last_created_at > now() - make_interval(secs => p_resend_cooldown_seconds) then
        v_remaining := greatest(
            1,
            ceil(extract(epoch from v_last_created_at + make_interval(secs => p_resend_cooldown_seconds) - now()))::integer
        );
        return query select 'cooldown'::text, v_remaining;
        return;
    end if;

    select count(*) into v_send_count
    from public.verification_codes
    where email = p_email and created_at >= now() - interval '1 hour';

    if v_send_count >= p_max_sends_per_hour then
        return query select 'hourly_limit'::text, 0;
        return;
    end if;

    insert into public.verification_codes (
        challenge_id, email, code_digest, expires_at, attempts_remaining
    ) values (
        p_challenge_id,
        p_email,
        p_code_digest,
        now() + make_interval(secs => p_expires_in_seconds),
        p_max_verify_attempts
    );
    return query select 'ok'::text, 0;
end;
$$;

create or replace function public.consume_verification_code(
    p_challenge_id text,
    p_email text,
    p_code_digest text
)
returns table(status text, attempts_remaining integer)
language plpgsql
security definer
set search_path = public
as $$
declare
    v_challenge public.verification_codes%rowtype;
    v_remaining integer;
begin
    select * into v_challenge
    from public.verification_codes
    where challenge_id = p_challenge_id and consumed_at is null
    for update;

    if not found then
        return query select 'missing'::text, 0;
        return;
    end if;
    if v_challenge.expires_at <= now() then
        delete from public.verification_codes where id = v_challenge.id;
        return query select 'expired'::text, 0;
        return;
    end if;
    if v_challenge.email <> p_email then
        return query select 'email_mismatch'::text, v_challenge.attempts_remaining::integer;
        return;
    end if;
    if v_challenge.code_digest <> p_code_digest then
        v_remaining := v_challenge.attempts_remaining - 1;
        if v_remaining <= 0 then
            delete from public.verification_codes where id = v_challenge.id;
            return query select 'locked'::text, 0;
            return;
        end if;
        update public.verification_codes
        set attempts_remaining = v_remaining
        where id = v_challenge.id;
        return query select 'incorrect'::text, v_remaining;
        return;
    end if;

    update public.verification_codes
    set consumed_at = now()
    where id = v_challenge.id;
    insert into public.users (email, last_login_at)
    values (p_email, now())
    on conflict (email) do update set last_login_at = excluded.last_login_at;
    return query select 'verified'::text, 0;
end;
$$;

revoke all on function public.issue_verification_code(text, text, text, integer, integer, integer, integer) from public, anon, authenticated;
revoke all on function public.consume_verification_code(text, text, text) from public, anon, authenticated;
grant execute on function public.issue_verification_code(text, text, text, integer, integer, integer, integer) to service_role;
grant execute on function public.consume_verification_code(text, text, text) to service_role;
