# Android beta handoff — 10 October 2026

## 0.3.2 installation diagnosis

User still saw the mint “Sounds familiar?” screen after attempting the update.
The 0.3.1 file downloaded back from Drive was byte-identical to the built APK and
contained only the new interface. Version 0.3.2 / Android build 3 now displays its
version on Home and Connection, so actual installed-version checks are unambiguous.
This release adds identification of the installed build; it does not change recording.

## 0.3.1 correction

The initial Android build cancelled microphone preparation when Android's first-use
permission activity temporarily backgrounded Vazam. A distinct permission phase now
waits for the foreground before native preparation; a hook-level regression simulates
background → permission granted → foreground → recording. Actual phone retest is
still needed; this is the diagnosed code defect matching the reported symptom.

The mobile interface now follows the live site, inspected at 390×844: purple/pink
microphone, compact header/controls, Single voice / Scene, Strip SFX, audio upload,
staged recording and a separate Identify action. Server address defaults correctly.
Recognition no longer uploads automatically at stop/15 seconds: it stages locally
until Identify. Failed requests retain the clip for retry/discard. Queries never enroll.
The beta intentionally keeps admin-only enrollment and YouTube tools on the website.

New file-picker cancellation and failed-cleanup regressions preserve ownership of
cached audio. Version is 0.3.1 / Android versionCode 2, same package/debug signer so
it can update 0.3.0 without clearing saved connection. New APK:
`artifacts/vazam-0.3.1-beta-arm64-test.apk`.

Server now accepts explicit `mode` and `isolate` fields. Single voice is the default;
scene invokes diarization, while single voice searches all references or selected show.
Deployed using existing runtime; backup `/opt/vazam-beta-backups/20261010-212916`.
An existing reference clip transcoded to 5-second AAC returned HTTP 200 and one match
in 8.8 seconds with isolation disabled and 20.8 seconds with Strip SFX enabled.
This checks integration, not held-out accuracy. Final verification: 28 mobile tests,
13 beta API tests, TypeScript, lint, native build, signature and ZIP alignment pass.
Download: https://drive.google.com/file/d/18QaEbTuAZf7fX1mInmG852_2cSIlNCJ6/view
Browser preview connection and show selection passed with no page errors; screenshots:
`/tmp/vazam-live-mobile.png` and `/tmp/vazam-app-mobile.png`.

## Initial activation update

Beta endpoints are now deployed at `https://vazam.nathanjoel.com`. The invitation is
stored only in the deployed `/opt/vazam/.env` and was supplied directly to the owner.
HTTPS status and supported catalogue return 200 with the invitation; missing beta
credentials and beta credentials on admin/enrollment/audio routes return 401.
Container health is healthy. The final image layers only `api.py` and `beta_api.py`
on the previous working runtime (image `vazam:latest`, digest
`sha256:887619ba685af16a9aac311b9904a06e83ccaf64313c064cd87194b8ad3dca24`).
Backup: `/opt/vazam-beta-backups/20261010-175656`; previous image tag:
`vazam:before-beta-20261010-175656`. Models, enrollment volumes and database were
preserved. Real phone recording/inference acceptance remains outstanding.


## Implemented

- Expo 57 / React Native 0.86.3 native Android shell, API 36, microphone permission,
  launcher artwork, invitation connection setup and encrypted credential storage.
- One recording owner for manual stop, native/JS 15-second cutoff, permission
  rejection, background/navigation cancellation, request abort and temporary-file
  removal. Show selection reaches the upload. Weak candidates become no match.
- `/beta` bearer boundary independent of admin Basic auth. Missing/short beta token
  disables it; enabling beta without admin credentials closes administrative routes.
- Catalogue includes only shows/characters with reference samples. Recognition
  retains character metadata, uses request-local temporary audio and vocal stems,
  and never enrolls queries. Client describes uploads and deletion.
- Upload limits: 8 MB before multipart parsing, 30-second upload deadline, real audio
  decode constrained to 1–20 seconds, single concurrent identification, shared
  invitation quotas of 60 requests/minute and 60 identifications/hour.

These in-memory limits are for a **single-worker private beta**. They are not a
public account system or distributed queue. Disconnecting on the phone does not
terminate server inference. Model execution itself is not yet hard-time-limited.

## Verification

- 203 backend tests pass (real ffmpeg decoding in beta tests; ML and database mocked).
- 22 mobile tests pass: recording lifecycle, API contract, catalogue failure/retry,
  selected-show flow and no-match rendering. Typecheck and lint checked separately.
- Lint and TypeScript checks pass. Native arm64 release APK builds. Local signing is the generated Android debug key,
  despite Gradle's `release` variant. This is a sideload candidate, not a Play artifact.
- Independent reviewer identified missing-admin exposure and failed-stop ownership;
  both fixed with regressions. Stalled JS timer handling now uses elapsed wall time.
- APK ZIP alignment and all 17 arm64 ELF libraries pass 16 KB alignment checks.
  Actual execution on a 16 KB device remains untested.
- No physical microphone, live-server round trip, accuracy or latency acceptance yet.
  Initial build made no production changes; see activation update above.

## Server activation

Deploy the reviewed `api.py` and new `beta_api.py` together using the existing Docker
build. Keep existing environment/model/enrollment volumes. `.dockerignore` excludes
local Android SDKs, binaries and private env files. `.env.example` documents config.

1. Keep **both** `VAZAM_AUTH_USER` and `VAZAM_AUTH_PASS` set for administration.
2. Generate a distinct random invitation (`python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`)
   and put it in deployed `.env` as `VAZAM_BETA_TOKEN`; keep it out of logs and bundles.
   Compose already loads `.env` through `env_file`; recreate the container for changes.
3. Use one uvicorn worker. Route the HTTPS hostname to the backend. Any outer proxy
   auth must allow beta Bearer requests without asking for administrator credentials.
4. Verify authenticated `/beta/status` and `/beta/catalogue`, unauthenticated beta
   rejection, and beta-token rejection at `/actors`, `/enroll` and stored-audio routes.
   `/health` is intentionally public. Check these without logging the invitation.
5. Give testers only the HTTPS origin, beta code, APK and the recording disclosure.
   Rotate or unset `VAZAM_BETA_TOKEN` to revoke this shared invitation.

The HTTPS origin and deployment credentials are not embedded in the APK. Server activation is verified above; actual device testing remains necessary.

## Physical-device acceptance

- Fresh install: connect; reject wrong code; relaunch restores connection; disconnect clears it.
- Deny microphone: useful recovery. Allow it: short recording manually stops and uploads once.
- Let 15 seconds elapse: automatic submission. Cancel during preparation, recording and
  upload; background the app and navigate away. Confirm microphone indicator switches off,
  no late result navigation, and no residual query files after successful cleanup.
- Select a supported show, search by character, record, inspect character/actor metadata
  and actor profile. Clear filter and repeat the inferred-show path.
- Offline, server busy, invalid audio and no-match scenarios remain usable and retryable.
- Measure real phone-query latency and known/unknown-voice error rates on held-out audio.
  Current reference coverage and uncalibrated thresholds remain substantial launch gaps.

## Before Play

Permanent package/publisher identity, release/upload signing and AAB, physical-device
including 16 KB device execution, broader voice references and measured accuracy,
published privacy/support pages and rights review, Data safety/content declarations,
listing screenshots/artwork, and the applicable Play testing track remain outstanding.
The October 2 [readiness audit](play-store-readiness.md) contains the broader assessment.
