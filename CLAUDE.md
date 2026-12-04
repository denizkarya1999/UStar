# CLAUDE.md

Guidance for Claude Code when working in this repository. The README describes what the app
does for its user. This file covers what you need to build and change the code safely.

## What this is

UStar is a native Android app (Kotlin, Android Views with View Binding) that detects and
tracks UOID (Underwater Optical Identification) tags with the phone camera. It estimates the
distance and the orientation of a tag with models that run on the phone through PyTorch
Mobile, and shows the result in an ARCore overlay. The repository also holds the notebooks
that trained the ResNet-18 models and 3D models of the tag.

- Application ID and namespace: `com.developer27.ustar`
- SDK levels: min 26, target 34, compile 34
- Version: `versionName` 1.0.1, `versionCode` 2
- Build: Gradle 8.9 (wrapper), Android Gradle Plugin 8.7.1, Kotlin 1.9.22

## Commands

The Gradle project is in the `UStar/` subfolder, not in the git root.

```bash
cd UStar
sh gradlew assembleDebug      # builds the debug APK
```

- `UStar/gradlew` is committed without the executable bit, so `./gradlew` fails on Linux and
  macOS. Run it through `sh` as shown.
- The Android SDK location comes from `UStar/local.properties`, which is not committed.
- There are no automated tests of the app. `UStar/app/src/test/` and
  `UStar/app/src/androidTest/` hold only the Android Studio example tests. There is no CI.

## Where things are

- `UStar/app/src/main/java/com/developer27/ustar/`: the activities at the top level, then
  `camera/` (`CameraHelper.kt`), `videoprocessing/` (`VideoProcessor.kt`, the live pipeline),
  `machinelearning/` (one file for each model, and `DynaSpa/` for tag detection and
  masking), `extras/` (the two local picture inference screens) and `storage/` (the
  prediction log).
- `UStar/app/src/main/assets/`: the model files, and the `models/` and `shaders/` folders
  with 3D objects, textures and GLSL shaders.
- `UStar/app/libs/ar-app-release.aar`: a prebuilt AR library. Its source is not in this
  repository. It provides the `SharedCameraActivity` that the manifest declares and
  `MainActivity.kt` starts.
- `Machine Learning/Real Images/` and `Machine Learning/Simulated Images/`: the four
  training notebooks.
- `3D Models/`: STL and Blender files of the tag, and a Unity scene file.

## Things to know before changing code

- **Test on a phone.** The build packages only the `armeabi-v7a` and `arm64-v8a` ABIs, the
  manifest requires ARCore and OpenGL ES 3.2, and the README says to run on an
  ARCore-supported physical device.
- **The model files are committed as ordinary git files.** There are eight in
  `UStar/app/src/main/assets/`: seven of about 45 MB and one of 95 MB, about 410 MB together.
  The README's step "Place required .pt model files in the assets directory" is out of date.
  Do not add or replace a model without being asked.
- **Four of the eight models are loaded by default:** `UStar_Denoising_CycleGAN.ptl`,
  `UStar_DynaSpa_ResNet50_UOID_Tag_Detection_Mobile.pt`, and the two
  `..._Simulated_Images_Ahmad.pt` files, which are the default `assetName` in
  `Optical_Ranging_ResNet18.kt` and `Orientation_Guidance_ResNet18.kt`.
- **The version is in two places that must agree:** `versionName` in
  `UStar/app/build.gradle.kts` and the "Version: 1.0.1" text in
  `UStar/app/src/main/res/layout/activity_about_xamera.xml`.
- **The release build type is signed with the debug signing config** in
  `UStar/app/build.gradle.kts`. No release signing config is defined.
- **Do not widen the storage permissions.** The manifest asks for the camera permission,
  keeps `WRITE_EXTERNAL_STORAGE` only up to SDK 28, and removes the broad storage permissions
  that the AR library would add. `MainActivity.kt` and `PredictionLogWriter.kt` save through
  `MediaStore` on Android 10 and later.
- **The notebooks have absolute paths** to datasets and export folders on the author's
  computer. The datasets are not in the repository. The notebooks export the models with
  `torch.jit.trace`.
- **The README is behind the code in places.** It names OpenGL ES 2.0 and does not mention
  the DynaSpa tag-detection model. Trust the manifest and the code.

## Writing style

Most commit subjects (88 of 95) have a dated prefix and a sentence in the past tense, for
example "<DKA - April 7th 2026> Integrated the new DynaSpa model." The most recent commit
uses a plain imperative subject instead, "Fix camera lifecycle and storage bugs". Use the
plain imperative form for new commits.
