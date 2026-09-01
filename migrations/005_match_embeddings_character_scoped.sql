-- 005_match_embeddings_character_scoped.sql
--
-- Three fixes to match_embeddings(), all consequences of the database having
-- become character-voice-only (see docs/next-steps.md, 17 June 2026):
--
-- 1. SHOW FILTER SCOPE. show_id_filter used to admit any embedding belonging to
--    an actor in that show's cast — including that actor's roles in *other*
--    shows. Correct when every embedding was an actor-level "Natural Voice";
--    wrong now that each one is a character voice. Measured before this
--    migration: filtering to "Witch Hat Atelier" returned 2 rows, both from
--    other shows. The filter now scopes to the *character's* show, falling back
--    to the old actor-cast behaviour only for rows with no character_id.
--
-- 2. ONE ROW PER CHARACTER. The function returned raw rows, so a character with
--    several stored clips (Franky had four) could occupy most of a top-k. Each
--    (actor, character) pair now contributes its single best-scoring clip, so
--    top_k means "top k characters" and the similarity means "best evidence for
--    this character" — which is what CONFIDENT/POSSIBLE_THRESHOLD were reasoned
--    about. Dedup runs over an over-fetched candidate set so the HNSW index
--    still orders the scan (a plain DISTINCT ON would force a full sort).
--
-- 3. PINNED search_path (Supabase lint 0011, function_search_path_mutable).
--
-- The return signature is unchanged, so CREATE OR REPLACE is enough.
--
-- Apply via the Supabase SQL editor (or `supabase db push`).

create or replace function public.match_embeddings(
    query_embedding vector,
    top_k integer default 5,
    show_id_filter integer default null
)
returns table(
    actor_id bigint,
    actor_name text,
    voice_label text,
    similarity double precision,
    character_id bigint,
    image_url text,
    show_title text
)
language sql
stable
set search_path = public, pg_temp
as $function$
    -- Over-fetch along the HNSW ordering, so that collapsing duplicate clips
    -- still leaves at least top_k distinct characters in all but pathological
    -- cases (one character holding >10x the clips of every rival).
    with candidates as (
        select
            e.actor_id     as actor_id,
            e.character_id as character_id,
            e.voice_label  as voice_label,
            1 - (e.embedding <=> query_embedding) as similarity
        from vazam_embeddings e
        left join vazam_characters ch on ch.id = e.character_id
        where show_id_filter is null
           or ch.show_id = show_id_filter
           or (e.character_id is null
               and e.actor_id in (
                   select c.actor_id
                   from vazam_characters c
                   where c.show_id = show_id_filter
               ))
        order by e.embedding <=> query_embedding
        limit greatest(top_k * 10, 50)
    ),
    best as (
        select distinct on (c.actor_id, c.character_id)
            c.actor_id, c.character_id, c.voice_label, c.similarity
        from candidates c
        order by c.actor_id, c.character_id, c.similarity desc
    )
    select
        b.actor_id,
        a.name as actor_name,
        b.voice_label,
        b.similarity,
        b.character_id,
        ch.image_url,
        sh.title as show_title
    from best b
    join vazam_actors a on a.id = b.actor_id
    left join vazam_characters ch on ch.id = b.character_id
    left join vazam_shows sh on sh.id = ch.show_id
    order by b.similarity desc
    limit top_k;
$function$;
