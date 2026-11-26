# Simple recognition UI — 0.4.2 / Android build 6

The user selected the structure of their supplied Shazam screenshots, superseding the earlier A/B concepts. This change is implemented in the Android app source.

- Dark home with one large microphone button, Library, search and Options.
- Dedicated listening state with concentric rings, actual recording duration, manual stop and cancellation.
- Upload, show selection, recording review, audio processing preferences, privacy and connection settings remain available through Options.
- Library contains Discoveries, Actors, Favourites and recent artwork. Saved results, search, deletion and actor profiles remain accessible.
- Bottom navigation removed; explicit controls provide routes back to listening.
- Uses a microphone symbol, not Shazam's logo.

## Verification

TypeScript and ESLint passed. All 38 tests across 8 suites passed, including home navigation, upload access, recording stop/cancel and Library navigation/filtering. Independent source review found no blocking regressions. Narrow-screen ring sizing was corrected following review. Git whitespace checks passed.

Android production bundle export also passed, including Hermes compilation (`/tmp/vazam-ui-042-export`).

Rendered appearance, accessibility on a device and live microphone recognition still need device verification.

## APK delivery

The offline Gradle build still fails during initialization with “Could not determine a usable wildcard IP for this machine”. Because this update changes only JavaScript UI, the APK was instead assembled from the existing 0.4.1 native runtime and a fresh production `expo export:embed` bundle compiled by the installed Hermes compiler. `scripts/package-ui-apk.py` updates the bundle, embedded Expo config and manifest version. The native BuildConfig remains from the base runtime; Android package metadata and the visible in-app build label are 0.4.2 / build 6.

All 17 image resources were verified against the existing APK. Final archive comparison confirms only the manifest, config and JS bundle changed; all native binaries are unchanged. APK signature verification, 16 KB zip alignment, archive integrity, package ID and version checks passed. The signing certificate matches 0.4.1, supporting an in-place update. No device installation test was available.

- File: `artifacts/vazam-0.4.2-beta-arm64.apk`
- Package: `com.vazam.app`, version 0.4.2, versionCode 6
- SHA-256: `9009a2cdf6ffc67284da5082079bdf4df997a578c9473f6d5cc336fedd4b5e39`
- Download: https://drive.google.com/file/d/1Y-ua2iB4fUVqkc3JoZZkp6cpH8a_3wvX/view?usp=drivesdk
