# Vazam 0.4 consumer-app rollout

## Delivered architecture

Four-tab Expo Android app: Listen (automatic recognition plus advanced review and
playback/upload), Discover (paginated shows, characters, actors and linked detail),
Library (SQLite metadata, favourites, search, tombstone deletion, cached artwork),
Settings (optional email OTP, explicit guest merge, sync, usage and account deletion).
The installed 0.3 invitation is retained. No service key is bundled in the app.

FastAPI `/v1` adds public catalogue/configuration/policy pages, authenticated durable
jobs, usage, owner-scoped library sync, feedback and account deletion. `/beta`
remains compatible. Supabase mutation RPCs are service-only. The API validates
sessions against Auth, including rejecting deleted users. All new tables have RLS;
client roles cannot mutate the jobs or bypass library tombstones.

The worker runs separately with one database lease. It bounds inference in a
subprocess to 120 seconds, kills its process group on cancellation/deadline, records
real stages and removes audio. Filesystem cleanup is independent of database
connectivity. Decode concurrency and upload attempts are bounded before inference;
atomic admission enforces 10/day, one active/user, three active globally, 60/hour.
Infrastructure failures refund the daily charge; cancellation after admission counts.

## Deployment state

Consumer migration was applied to Supabase `rpmcsbgtsvpoczpycozr` on 11 October 2026.
Transaction assertions (rolled back) verified idempotency, active-user limit,
queue capacity, single-worker claims, tombstones and restricted mutation grants.
Existing reference-table RLS intentionally has no ordinary-client policies. The
security advisor still notes the pre-existing vector extension in public; moving
that requires a separate reference-RPC migration, not broad permission changes.

Initial 0.4 compatible API deployed to `/opt/vazam`, preserving the ML image runtime.
Rollback backup: `/opt/vazam-beta-backups/20261011-101527` and image tag
`vazam:before-040-20261011-101527`. Subsequent compatible overlays retain their own
backup timestamp. `requirements.runtime.lock` captures the tested runtime versions.

Guest/account flags remain disabled because Supabase anonymous sign-in was disabled
and no verified SMTP/support details were supplied. Existing invitation recognition
works; catalogue/library features do not depend on email accounts. Do not advertise
cloud sync or resumable recognition as enabled for existing invitation requests.

## Enable the consumer service

1. Enable Anonymous Sign-Ins in Supabase Auth, configure abuse protection and review
   guest identity retention. Keep single-process API/one inference worker on this host.
2. Set `SUPABASE_PUBLISHABLE_KEY`, `VAZAM_CONSUMER_ENABLED=1` and `VAZAM_QUERY_DIR=/queries`
   in `/opt/vazam/.env`. The publishable key is public; `SUPABASE_KEY` remains server-only.
3. `docker compose --profile consumer up -d --no-build vazam recognition-worker`.
   Check `/health`, `/v1/config` and a real guest upload before widening access.
4. Configure a verified SMTP sender and email OTP templates for both magic-link
   sign-in and email-change verification, including `{{ .Token }}`. Verify new-user
   linking and existing-user codes before setting `VAZAM_EMAIL_ENABLED=1`.
5. Set `VAZAM_SUPPORT_EMAIL`; verify in-app and web deletion at
   `https://vazam.nathanjoel.com/v1/account-deletion` and policy at `/v1/privacy`.

No CAPTCHA integration is shipped yet: Supabase's default guest IP rate limits plus
server quotas are a private-test baseline, not a complete public abuse assessment.
Guests can reset their identity by reinstalling; daily allowance is per identity.

## Backups and rollback

Back up reference metadata and permitted enrollment assets separately from consumer
operations. Exclude the `vazam-queries` volume and `vazam_jobs` payloads from application
backups. Supabase platform backups may still include operational rows: confirm their
actual retention before publishing a precise retention claim. Never back up raw queries.
Keep deletion tombstones through library restore, and replay account/record deletions
before reopening sync. Test restore into a separate Supabase project before public launch.

Rollback application code/image/compose from the timestamped private backup, then
`docker compose up -d --no-build vazam`. Stop the consumer worker and set consumer/email
flags off before rollback. Additive consumer tables may remain; do not drop user data
as an application rollback step. Restoring `.env` must preserve any later credential changes.

## Verification and remaining release gates

- 215 Python regression tests passed; new tests cover auth rejection, ownership,
  anonymous-account restrictions, oversized/invalid audio, ambiguous queue commits,
  pre-decode limits, cleanup without DB and character-level evaluation.
- Mobile typecheck/lint and existing recording tests run; SQLite adapter, idempotent
  history, owner isolation, tombstones and concurrent guest-merge regression added.
- One real-runtime durable job completed with an ephemeral test identity and existing
  reference audio, duplicate submission returned the same ID, usage counted once,
  and raw audio was removed. Identity and records were deleted afterward.
- That functional sample took 74.56 seconds while Gradle was building. It is neither
  a held-out accuracy result nor a passing unloaded p95 latency measurement.
- No Android emulator/KVM or attached phone is available here. Earlier 0.3.2 Luffy
  recognition was confirmed by the user. The new APK needs physical-device checks
  for first permission, playback, repeated stop, background/resume, poor network,
  TalkBack, large text, small screens and several Android versions.

`consumer_eval.py` enforces the agreed actor+character, negative and latency gates.
No held-out dataset was supplied. Run `scripts/export_reference_audit.py` to prepare
language/provenance/permission review. Artwork rights need review too. Narrow the
advertised catalogue if evidence fails; do not relax the gates to claim readiness.

Public release still needs Play Console access, a production upload key/AAB, final
support/operator details, verified data-safety declarations, content ratings,
rights-cleared assets, physical-device acceptance and applicable closed-testing
requirements. APK 0.4 is a private testing build signed with the existing debug
identity for upgrade compatibility; it is not a Play-ready signed release.
