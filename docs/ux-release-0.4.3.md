# Listening pulse — 0.4.3 / build 7

Following the user's confirmation that 0.4.2 installs and identifies audio, this update adds a continuous native-driver animation while recording. The microphone breathes gently, the inner halo expands/contracts, and an outer ripple grows and fades every 1.8 seconds. It runs even without microphone metering data. The timer remains visible.

Animation stops on leaving recording, backgrounding, cancellation or unmount, and is disabled by Android's reduced-motion preference. The existing processing indicator remains after capture.

TypeScript, ESLint and all 38 tests passed. Production Android bundle export and Hermes compilation passed. Packaged with the same unchanged native runtime and offline method documented in ux-release-0.4.2.md. Verified all 17 image resources, archive integrity, embedded bundle/config, package version, signing certificate and 16 KB alignment. Native binaries are unchanged. Visual smoothness still requires device verification.

- APK: `artifacts/vazam-0.4.3-beta-arm64.apk`
- Package: `com.vazam.app`; versionCode 7
- SHA-256: `e43526aacfa42f8722e51da5e40391b22d25bf67c61428c7117fa5777b4e0749`
- Download: https://drive.google.com/file/d/1ShgLbDrqZPYWzjDBxPfBtupcScRAoyCo/view?usp=drivesdk

Packaging script now takes export directory and unsigned output path as arguments and reads version metadata from app/app.json. It remains limited to JavaScript-only updates with unchanged native dependencies/resources and equal-length manifest version strings.
