# UX update — 0.4.1 / Android build 5

Implemented on 11 October 2026 from `design-research.md`. This release focuses on Listen, result exploration, and retry recovery; the proposed Library visual redesign and larger catalogue work remain future work.

## Delivered

- Stable purple/pink microphone with always-discoverable upload and listening options. Less frequent controls live in a dismissible sheet. Selected show stays visible; choosing a show switches to single-voice mode.
- Recording uses a stop icon, elapsed capture time, and a meter driven by Expo's actual recorder status. Reduced-motion preference hides the changing meter. No synthetic waveform or made-up progress percentage.
- Processing copy only promises resumability after a consumer job reports a stage. Invitation recognition asks the user to keep the app open.
- Results scroll as a whole, with character artwork, actor/profile and character/show links, related catalogue credits, explicit favourites, and useful no-match/wrong-match recovery.
- Related credits load independently; failure can be retried without losing the match. Current Mayumi Tanaka catalogue contains only Luffy, so its related-roles section honestly reports no other roles.
- Retry explicitly returns to Listen and merges existing Home params, preserving the chosen show. Settings distinguishes invitation access, guest session, and disconnected states.

## Verification

- TypeScript and ESLint passed; 35 tests passed across seven suites. Targeted navigation tests passed again after updating the router test to the current API.
- Added regression coverage for the installed tab router preserving a show on retry, options changing mode without recording, show selection requesting single mode, related-credit failure/retry/deduplication/navigation, and measured audio levels disappearing when recording ends.
- Independent read-only review found two navigation issues: retry clearing params and show selection retaining scene mode. Both fixed and covered.
- Browser at 390×844 and 320×568: options keep mic position, Done and Escape dismiss, Settings reports invitation required, Library retry opens Listen, favourite persists, wrong-match recovery appears, real catalogue actor profile opens. No page errors. Escape verification waits for the modal's active dialog state before sending the key.
- Browser used locally seeded result fixtures plus real read-only catalogue/actor requests; no live recognition or production writes. Related-role populated/error states have unit coverage. The real Luffy flow covers the empty-related-role state.
- Native arm64 release variant built successfully; APK version/package, signature continuity with 0.4.0, and 16 KB ZIP alignment checked. This remains a private beta signed with the existing debug certificate, not a Play upload artifact.
- Physical microphone, native metering, Android Back/TalkBack focus, large system font, and native playback remain device checks. Browser recording is intentionally disabled.

The native meter uses the documented `isMeteringEnabled` and `getStatus().metering` fields in [Expo Audio](https://docs.expo.dev/versions/latest/sdk/audio/), checked against the installed package types.

## Artifact

- Local: `artifacts/vazam-0.4.1-beta-arm64.apk`
- Package: `com.vazam.app`; version `0.4.1`; versionCode `5`
- Size: 35,011,335 bytes
- SHA-256: `090be017f529268424aca5b74ee80a89305f88ff9095e9e75df205bdcaedf473`
- Download: https://drive.google.com/file/d/134HOWkpcGNEM2LofCGkqqH5DKVuhEWsL/view?usp=drivesdk
- Upload completed through the Google Drive connector; metadata readback confirmed filename, APK MIME type and byte count. Sharing was not expanded.

## Reproduction

From `app/`: `npm run typecheck`, `npm run lint`, `npm test -- --runInBand`.

Browser export: `npx expo export --platform web --output-dir /tmp/vazam-ux-preview`; serve on localhost:3098 and run `/tmp/vazam-ux-verify.cjs` with the locally installed Playwright. Screenshots: `/tmp/vazam-041-{home,options,small,result}.png`.

Native: use the existing `.android-tools` JDK/SDK/Gradle directories and `:app:assembleRelease -PreactNativeArchitectures=arm64-v8a --no-daemon --max-workers=2`. Expo config and generated native version are both bumped. No backend deployment or auth configuration change was needed.
