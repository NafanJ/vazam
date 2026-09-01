-- 006_enable_rls.sql
--
-- Row Level Security was disabled on every vazam_* table, which meant the
-- Supabase *anon* key — the key designed to be publishable — granted full read
-- and write on all of them through PostgREST. Nothing exploited it (the backend
-- holds the service-role key and the dashboard talks to FastAPI, not to
-- Supabase directly), but the exposure depends on the key, not on our client.
--
-- No policies are created. The service role bypasses RLS entirely, so the API
-- is unaffected; anon and authenticated simply lose access. Verified after
-- applying: service_role still reads every row, anon reads none.
--
-- If a client is ever pointed straight at Supabase with the anon key, it needs
-- explicit read policies first — this migration would otherwise make it 403.
--
-- Rollback: alter table <t> disable row level security;
--
-- Applied to the live project 1 Sep 2026.

alter table public.vazam_actors     enable row level security;
alter table public.vazam_shows      enable row level security;
alter table public.vazam_characters enable row level security;
alter table public.vazam_embeddings enable row level security;
