-- Additive consumer data. Reference tables and /beta are unchanged.
create table public.vazam_jobs (
 id uuid primary key, user_id uuid not null references auth.users(id) on delete cascade,
 idempotency_key uuid not null, status text not null default 'queued' check(status in ('queued','processing','completed','failed','cancelled')),
 stage text not null default 'queued', options jsonb not null default '{}', result jsonb, error_code text,
 charged boolean not null default true, created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
 lease_until timestamptz, lease_token uuid, unique(user_id,idempotency_key)
);
create index vazam_jobs_queue on public.vazam_jobs(status,created_at);
create index vazam_jobs_owner on public.vazam_jobs(user_id,created_at);
create table public.vazam_library (
 user_id uuid not null references auth.users(id) on delete cascade, id uuid not null,
 body jsonb not null, updated_at timestamptz not null default now(), deleted boolean not null default false,
 primary key(user_id,id)
);
create table public.vazam_feedback (
 user_id uuid not null references auth.users(id) on delete cascade, discovery_id uuid not null,
 verdict text not null check(verdict in ('right','wrong','unsure')), updated_at timestamptz not null default now(),
 primary key(user_id,discovery_id)
);
alter table public.vazam_jobs enable row level security;
alter table public.vazam_library enable row level security;
alter table public.vazam_feedback enable row level security;
revoke all on public.vazam_jobs, public.vazam_library, public.vazam_feedback from anon,authenticated;
grant select on public.vazam_jobs, public.vazam_library, public.vazam_feedback to authenticated;
grant all on public.vazam_jobs, public.vazam_library, public.vazam_feedback to service_role;
create policy own_jobs on public.vazam_jobs for select to authenticated using ((select auth.uid())=user_id);
create policy own_library on public.vazam_library for select to authenticated using ((select auth.uid())=user_id and not coalesce((select auth.jwt())->>'is_anonymous','true')::boolean);
create policy own_feedback on public.vazam_feedback for select to authenticated using ((select auth.uid())=user_id);
-- Only the trusted API admits work. Lock serializes quotas across API processes.
create function public.vazam_admit_job(p_id uuid,p_user uuid,p_key uuid,p_options jsonb,p_daily int default 10,p_hourly int default 60)
returns jsonb language plpgsql security invoker set search_path=public,pg_temp as $$
declare existing public.vazam_jobs; total int;
begin
 perform pg_advisory_xact_lock(8672301);
 select * into existing from public.vazam_jobs where user_id=p_user and idempotency_key=p_key;
 if found then return to_jsonb(existing); end if;
 if exists(select 1 from public.vazam_jobs where user_id=p_user and status in ('queued','processing')) then raise exception 'active_job'; end if;
 select count(*) into total from public.vazam_jobs where user_id=p_user and charged and created_at>=date_trunc('day',now() at time zone 'UTC') at time zone 'UTC';
 if total>=p_daily then raise exception 'daily_limit'; end if;
 select count(*) into total from public.vazam_jobs where created_at>now()-interval '1 hour' and charged;
 if total>=p_hourly then raise exception 'hourly_limit'; end if;
 select count(*) into total from public.vazam_jobs where status in ('queued','processing');
 if total>=3 then raise exception 'queue_full'; end if;
 insert into public.vazam_jobs(id,user_id,idempotency_key,options) values(p_id,p_user,p_key,p_options) returning * into existing;
 return to_jsonb(existing);
end $$;
create function public.vazam_claim_job(p_token uuid) returns jsonb language plpgsql security invoker set search_path=public,pg_temp as $$
declare picked public.vazam_jobs;
begin
 perform pg_advisory_xact_lock(8672301);
 update public.vazam_jobs set status='failed',stage='failed',error_code='worker_interrupted',charged=false,updated_at=now(),lease_until=null where status='processing' and lease_until<now();
 if exists(select 1 from public.vazam_jobs where status='processing') then return null; end if;
 select * into picked from public.vazam_jobs where status='queued' order by created_at limit 1 for update skip locked;
 if not found then return null; end if;
 update public.vazam_jobs set status='processing',stage='identifying',lease_token=p_token,lease_until=now()+interval '150 seconds',updated_at=now() where id=picked.id returning * into picked;
 return to_jsonb(picked);
end $$;
-- Revision checks prevent a stale device resurrecting a deleted discovery.
create function public.vazam_sync_item(p_user uuid,p_id uuid,p_body jsonb,p_deleted boolean,p_updated timestamptz)
returns void language sql security invoker set search_path=public,pg_temp as $$
 insert into public.vazam_library(user_id,id,body,deleted,updated_at) values(p_user,p_id,p_body,p_deleted,least(p_updated,now()))
 on conflict(user_id,id) do update set body=excluded.body,deleted=excluded.deleted,updated_at=excluded.updated_at
 where not vazam_library.deleted and excluded.updated_at>vazam_library.updated_at;
$$;
revoke all on function public.vazam_admit_job(uuid,uuid,uuid,jsonb,int,int), public.vazam_claim_job(uuid), public.vazam_sync_item(uuid,uuid,jsonb,boolean,timestamptz) from public,anon,authenticated;
grant execute on function public.vazam_admit_job(uuid,uuid,uuid,jsonb,int,int), public.vazam_claim_job(uuid), public.vazam_sync_item(uuid,uuid,jsonb,boolean,timestamptz) to service_role;
