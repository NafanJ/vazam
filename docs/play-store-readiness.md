# Vazam — Google Play readiness

Assessed 2 October 2026 against the local checkout at `e84da9a`, the running
Vazam container, read-only queries of the live Supabase database, and current
Google Play documentation. This is a release assessment, not evidence of an
Android device test or approval in Play Console.

Vazam has a working backend and a deployed web tool. It is not yet ready for a
public Android release. The immediate milestone should be an installable,
reliable Android beta with an explicit supported catalogue and measured results.

## What already exists

- Audio isolation, speech detection, speaker separation, vector matching,
  verification across short audio windows, and show inference.
- A React web dashboard for recognition, reference-clip enrollment, character
  administration, and importing show metadata.
- React Native screens for listening, results, show search, and actor profiles.
- A healthy running Docker container and an active, healthy Supabase project.
  HTTP Basic credentials are configured in the deployment environment file.
- All five live `vazam_*` tables have row-level security enabled, with no RLS
  policies granting ordinary client access. The Python backend uses the service
  role. The checked-in schema does not capture those RLS settings; reproduce
  them in migrations before relying on a new environment.

The catalogue is much smaller than its metadata suggests:

| Show | Character records | Characters with voice references | Reference embeddings |
| --- | ---: | ---: | ---: |
| ONE PIECE | 521 | 10 | 13 |
| Attack on Titan | 81 | 7 | 9 |
| Kagurabachi | 3 | 1 | 1 |
| Cowboy Bebop | 55 | 0 | 0 |
| Witch Hat Atelier | 61 | 0 | 0 |
| **Total** | **721** | **18** | **23** |

There are 489 actor records, but only 18 actors with voice references. Importing
a cast does not make its voices recognizable. These counts describe available
references, not proven accuracy for those characters.

## Release blockers, in order

### 1. Produce a real Android build

`app/` has no native Android project, Gradle configuration, application manifest,
or JavaScript registration entry point. Its `android` script cannot currently
produce an installable app. React Native is pinned to 0.73.2, a version listed
as unmaintained in the [React Native version archive](https://reactnative.dev/versions).

Create the Android project on a maintained toolchain, register the application,
configure its package ID, versions, microphone permissions, icon and splash
screen, and establish a reproducible signed release build. New Google Play
submissions currently need **Android 16 / API 36 or higher**.
[Google target API requirements](https://support.google.com/googleplay/android-developer/answer/11926878?hl=en).

Validate the native libraries on 64-bit devices with 16 KB memory pages. Google's
current guidance requires support for these devices and states that unsupported
app updates will be blocked from 1 February 2027; check the final bundle and
Play Console for the applicable release checks.
[Android page-size guidance](https://developer.android.com/guide/practices/page-sizes).

**Acceptance:** a release build installs and starts on a physical Android phone,
records without Metro, and produces a signed Android App Bundle suitable for a
Play test track. Signing credentials stay outside the repository.

### 2. Finish the recording and result flow

Source inspection found several concrete defects that the four API-client tests
do not cover:

| Finding | Evidence | Required outcome |
| --- | --- | --- |
| Requests point at the phone's localhost | `app/src/api/vazam.ts`: fixed `http://localhost:8000`; `setBaseUrl` has no application caller | Build-time HTTPS endpoint configuration and a consumer access path that works with the server |
| The current server's Basic authentication is unsupported by the mobile client | `api.py` gates all routes except `/health`; mobile Axios client supplies no authentication | Separate consumer recognition from privileged administration; never ship the shared admin credential |
| Automatic stop never submits | `useRecorder.ts` timer calls `stop()`; `HomeScreen.tsx` submits only in its manual-stop button handler | Manual stop and the 15-second cutoff both submit exactly once |
| The show selection is ignored | `ShowSearchScreen.tsx` sends `selectedShow`; Home never reads route parameters; navigation types define `Home: undefined` | Selecting and clearing a show updates the visible filter and actual request |
| Processing state is never entered | `stop()` sets `done`; no code sets `processing` despite the spinner and disabled-button implementation | A clear busy state, no overlapping submissions, cancellation and retry behavior |
| Android audio is mislabeled | Recorder uses AAC with the installed native library's default MPEG-4 container, but writes a `.wav` path and uploads `audio/wav` | Matching codec, container, extension, MIME type, and verified backend decoding |
| Show search has no error recovery | Promises use `then/finally` with no rejection handler or stale-result protection | Recoverable network errors and correctly ordered search results |
| Very weak candidates still look like a possible answer | `ResultsScreen.tsx` distinguishes an empty list from a confident top result, but labels other nonempty lists as possible | Treat `match_level: none` as no reliable match, with useful retry/coverage guidance |
| Similarity is presented as a probability | `ResultsScreen.tsx` and `ResultCard.tsx` multiply cosine similarity by 100 and call it confidence | Use honest qualitative match wording until scores are calibrated |
| Character metadata does not reach normal JSON results | `pipeline.IdentificationResult.to_dict()` includes character ID, image and show, but `api.IdentificationMatch` and the mobile type omit them | Preserve useful metadata through response serialization and render clear character/actor/show results |

The recorder dependency contains a runtime permission request, but there is no
finished application flow for explaining microphone upload, handling denial or
permanent denial, and returning from Android Settings. Backgrounding, audio
interruptions, repeated taps, navigation away, and temporary-file cleanup need
device verification too.

**Acceptance:** first launch → microphone explanation/permission → record →
stop or automatic cutoff → result → actor profile → retry works on device;
denied permission, offline service, cancellation, silence and unknown voices
all recover without a crash or a misleading result.

### 3. Demonstrate recognition quality and useful coverage

The benchmark harness exists, but the local `benchmark/` tree contains **zero
audio clips**, and no `runs/` reports exist. The 0.70/0.50 similarity thresholds
remain explicitly uncalibrated. Historical hand-picked successes establish
feasibility, not general accuracy on a phone pointed at a TV.

Start with a deliberately narrow beta catalogue, using the existing ONE PIECE
and Attack on Titan references. State the supported characters and audio
languages. Show users when a show has metadata but no recognizable voices.

Collect held-out phone-microphone recordings following `benchmark/README.md`,
including unfamiliar speakers, silence, music, multiple speakers and ordinary
room noise. Keep evaluation clips separate from enrollment/training material.
Run `eval.py` and report top-1 accuracy, precision of confident claims, unknown
voice false positives, and latency. Broaden the catalogue only as those results
justify it. The existing source links and metadata tools help with expansion;
they do not substitute for reference audio or evaluation.

**Acceptance:** a reproducible baseline and reviewed release thresholds for the
advertised catalogue, with reliable abstention on unsupported audio.

### 4. Prepare the service for public clients

The current deployment is a private CPU service protected by a shared Basic
password. Its identification routes perform synchronous ML work inside async
request handlers. The mobile client always enables isolation and gives requests
30 seconds, but no current phone-query latency or concurrency measurements are
available. Historical timings for long enrollment clips must not be presented
as timings for 15-second recognition requests.

Before opening access:

- Keep enrollment, audio playback/deletion, character edits, show imports and
  server-side URL fetching behind separate admin authorization.
- Add enforced upload-byte and decoded-duration limits, accepted-format checks,
  request quotas, and a bounded inference worker/queue. `_save_upload` currently
  reads the whole upload without an application-level size limit.
- Make authentication configuration fail safely for a production deployment;
  the current guard disables authentication if either credential is missing.
- Measure warm/cold recognition times and concurrent use; choose hardware from
  those results. Keep health/status requests responsive during inference.
- Add crash/error reporting, service monitoring, backups for the database and
  enrolled-audio volume, a restore procedure, and a release/rollback process.

**Acceptance:** an ordinary client can recognize a clip but cannot modify the
catalogue or retrieve enrolled recordings; oversized requests are rejected and
expected beta traffic stays within measured latency and resource budgets.

### 5. Make audio handling and content use ready for publication

Normal identify uploads are saved temporarily and removed in `finally` blocks.
Enrollment deliberately retains raw recordings in a persistent volume and
records their filenames in Supabase; **three live embeddings currently have
stored-audio references**. That does not prove the referenced files are present,
but it makes the old plan's blanket "no audio retention" statement inaccurate.
The mobile cache also lacks explicit deletion after use.

Prepare an accessible public privacy policy, an in-app link, an explanation of
off-device audio processing before recording/upload, and an accurate Google
Play Data safety declaration. Define retention, deletion, backups, logs and
whether contributions may improve the reference database. Enrollment needs a
separate, understandable opt-in if offered to consumers.
[Google User Data policy](https://support.google.com/googleplay/android-developer/answer/10144311?hl=en),
[Data safety guidance](https://support.google.com/googleplay/android-developer/answer/10787469?hl=en).

Review documented rights and provider terms for reference recordings, character
art, actor photographs, metadata and ML models before publication. There is no
completed rights review in this checkout. Source URLs alone are not evidence of
permission; retain a support/takedown contact and use cleared listing assets.
[Google Play intellectual property policy](https://support.google.com/googleplay/android-developer/answer/9888072?hl=en).

User accounts are not necessary for the proposed beta. If account creation is
added, Google's account-deletion requirements also apply.
[Google User Data policy](https://support.google.com/googleplay/android-developer/answer/10144311?hl=en).

### 6. Complete the Play release package and device testing

No release assets or Play configuration were found in the checkout. Play Console
access and account setup were not checked, so their absence cannot be inferred.
The release work includes a verified developer account, the signed bundle and
Play App Signing, store icon/screenshots/description, support contact, content
rating, audience and ads declarations, and reviewer access instructions where
needed.
[Create and set up an app](https://support.google.com/googleplay/android-developer/answer/9859152?hl=en),
[Prepare an app for review](https://support.google.com/googleplay/android-developer/answer/9859455?hl=en).

For a **personal developer account created after 13 November 2023**, production
access requires a closed test with at least **12 testers continuously opted in
for 14 days**, followed by an application for production access. This is
conditional on the account; completing the time period is not automatic approval.
[Google testing requirements](https://support.google.com/googleplay/android-developer/answer/14151465?hl=en).

Test the release build on multiple Android versions and screen sizes, including
TalkBack, large text, permission changes, interruptions, poor networks and a
16 KB device/emulator. Review Play's pre-launch results before production.

## Product improvements after the core beta works

Local recognition history with a clear-history action, saved results/sharing,
help/support, better character artwork, and accessibility polish would make the
app more useful. Web history already exists, but it has not been brought into
the mobile client. These are product improvements; history, accounts, social
features and subscriptions are not prerequisites imposed by Google Play.

## Verification from this assessment

| Check | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q` | 191 passed; one test-client dependency deprecation warning |
| `cd app && npm test -- --runInBand` | 4 API-client tests passed |
| `cd app && npm run typecheck` | Passed |
| `cd app && npm run lint` | Passed |
| `cd web && npm run build` | Passed |
| Docker container status | Running, healthy |
| Supabase project and catalogue | Healthy; counts and RLS inspected read-only |
| Native Android build/device tests | Not possible with the current source-only project; not run |
| Held-out recognition/latency evaluation | Not run; benchmark recordings absent |
| Play Console/account/listing status | Not inspected |

Backend tests mock ML and Supabase; mobile tests mock Axios. Passing these checks
does not establish native audio compatibility, production recognition accuracy,
response time, or store acceptance. No production code, data, or infrastructure
was changed during this assessment.
