# Vazam Android beta

Private beta client, version 0.3.1. Requires a Vazam backend with `/beta` routes,
a public HTTPS origin, and a separate invitation code. The app never needs admin
credentials or a Supabase service key.

## Development and checks

Use Node >=22.13 (tested with 26.7), then from `app/`:

```sh
npm ci
npm run typecheck
npm run lint
npm test -- --runInBand
npx expo prebuild --platform android --no-install
```

Expo generates the ignored native project from `app.json`. Android configuration
currently targets API 36 and uses `com.vazam.app`; confirm the permanent package
name before registering a Play listing. Source changes normally need no prebuild;
plugin/manifest changes do.

## Local APK

Install JDK 21 and the Android SDK (platform 36, build-tools 36.0.0,
NDK 27.1.12297006), expose `JAVA_HOME` and `ANDROID_HOME`, then:

```sh
cd android
NODE_ENV=production ./gradlew :app:assembleRelease -PreactNativeArchitectures=arm64-v8a --no-daemon --max-workers=2
```

Output: `android/app/build/outputs/apk/release/app-release.apk`.
This local Expo template uses the **debug signing key even for this release build**.
It is suitable for private sideload testing only, not Play submission. The arm64
build runs on compatible physical phones, not x86 emulators. `eas.json` also has
preview APK and production AAB profiles; EAS project linkage, upload signing and
Play App Signing still need setup. Do not ship a store build with the debug key.

## Connect

Install the APK, open Connection, enter the server's HTTPS origin and invitation
code, and test/save. Android keeps the code in SecureStore. Disconnect removes it.
No code is embedded in the bundle. Optional `EXPO_PUBLIC_API_URL` prepopulates only
the nonsecret server address. Browser rendering is a preview; recording requires
the native Android app.

See [beta handoff](../docs/android-beta.md) for server setup and device acceptance.
