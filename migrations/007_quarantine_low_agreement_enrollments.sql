-- 007_quarantine_low_agreement_enrollments.sql
--
-- Data cleanup for references written by the pre-guard /enroll path.
--
-- Until the agreement guard landed (pipeline.MIN_ENROLL_AGREEMENT, enforced in
-- api.enroll / api.enroll_url), the dashboard's "Correct?" button embedded a
-- clip and inserted it with no check that it resembled the character it was
-- filed under, and without recording duration_s or quality_score. 13 of the 29
-- live embeddings came in that way. Scored against each character's curated
-- character_clip reference, six of the eleven comparable ones fell below
-- POSSIBLE_THRESHOLD — the bar under which the system refuses to make a claim
-- at all — the worst at cosine 0.069, effectively a random vector.
--
-- Step 1 backfills the agreement score onto every dashboard enrollment, so old
-- rows carry the same measurement new ones now record at write time.
--
-- Step 2 moves the sub-threshold rows to vazam_embeddings_quarantine rather
-- than deleting them. They can never match anything and they consume top-k
-- slots, so they must leave the search path — but most have neither audio_path
-- nor source_url, so they cannot be regenerated, and they are the only
-- real-world evidence available for calibrating the thresholds later.
--
-- Restore one row:
--   insert into vazam_embeddings (actor_id, character_id, voice_label, embedding,
--          audio_source, verified, contributor_id, source_url, duration_s,
--          quality_score, audio_path)
--   select actor_id, character_id, voice_label, embedding, audio_source, verified,
--          contributor_id, source_url, duration_s, quality_score, audio_path
--   from vazam_embeddings_quarantine where id = <id>;
--
-- Applied to the live project 1 Sep 2026: 29 embeddings → 23 live + 6
-- quarantined, no character left without a reference.

-- ── 1. Backfill agreement onto pre-guard enrollments ─────────────────────────
update vazam_embeddings e
set quality_score = sub.agreement
from (
    select e1.id,
           max(1 - (e1.embedding <=> e2.embedding)) as agreement
    from vazam_embeddings e1
    join vazam_embeddings e2
      on e2.character_id = e1.character_id
     and e2.id <> e1.id
     and e2.audio_source = 'character_clip'
    where e1.audio_source like 'dashboard-enroll%'
    group by e1.id
) sub
where e.id = sub.id;

-- ── 2. Move sub-threshold enrollments out of the search path ─────────────────
create table if not exists vazam_embeddings_quarantine as
    select *, now() as quarantined_at, ''::text as reason
    from vazam_embeddings where false;

alter table vazam_embeddings_quarantine enable row level security;

insert into vazam_embeddings_quarantine
select e.*, now(),
       'unguarded dashboard enrollment; agreement ' ||
       to_char(e.quality_score, 'FM0.000') || ' with the curated reference'
from vazam_embeddings e
where e.audio_source like 'dashboard-enroll%'
  and e.quality_score is not null
  and e.quality_score < 0.50;

delete from vazam_embeddings e
where e.audio_source like 'dashboard-enroll%'
  and e.quality_score is not null
  and e.quality_score < 0.50;
