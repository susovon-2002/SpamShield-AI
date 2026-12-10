# Android integration status

This is a native Kotlin Android app for local SMS classification. The receiver uses the official SMS_RECEIVED broadcast and reconstructs multipart messages. Inference runs in a background executor. It records sender, ML/DL labels, risk/confidence, latency and time, but never saves the message body. The app requests no internet permission.

### Android model-load fix

The earlier app reported “Local model: not installed” even though the source asset existed. Android Gradle automatically expanded the .gz asset and renamed it inside the APK, so AssetManager.open("sms_model.json.gz") could not find it. The gzip bytes are now stored as sms_model.bin, which Gradle preserves, and Kotlin opens that exact path before decompressing it. Startup now performs a real load and inference self-test and displays a diagnostic if either step fails.

The APK bundles two already-trained SMS models:

- **Primary ML:** the local SGD TF-IDF softmax model. Grouped held-out accuracy 0.8100, macro-F1 0.8333. The exported score implementation agreed with Python labels on 200 test messages; the bundle report records probability parity.
- **Secondary DL:** the existing TextCNN checkpoint converted to ONNX, plus the training tokenizer vocabulary. ONNX logits matched PyTorch within 2.4e-6 maximum absolute error on a 200-message test slice. Its held-out accuracy is 0.7613 and macro-F1 0.7860.

An equal-weight ML/TextCNN vote measured lower macro-F1 (0.8231) than the ML model alone (0.8333), so Android uses ML as its primary decision and shows TextCNN separately rather than combining them. The ML high-risk threshold was calibrated on validation data at 0.9234, with 0.50% validation false-positive rate; held-out test quarantine recall was about 30%. It is not a guarantee for a phone's live SMS.

The app now shows ML and TextCNN readiness, load/self-test failures, sample classification output, and recent incoming-SMS detections with confidence/risk and latency. Detection history stores no full message body. The bundled models run without network access.

### Android filtering limits

The current app receives the official non-default SMS notification broadcast, classifies and alerts locally, and records the prediction. It does not block or move a message from the system inbox. Android reserves direct SMS-provider writes and the SMS-delivery broadcast for the user-selected default SMS application; becoming that handler also requires a functioning SMS client and MMS delivery support. This build does not request that role, to avoid replacing the user's existing messaging app with an incomplete client. No carrier-level blocking is claimed.

The Kotlin runtime has not yet been exercised on a physical device because no device is attached to the build computer. The APK build and embedded assets have been verified. Build requires Android SDK Platform 36, JDK 17, and Gradle 8.11.1 or newer. The APK uses ONNX Runtime native libraries for ARM64 and ARMv7 phones.

## Build and install

The debug APK is built at `app/build/outputs/apk/debug/app-debug.apk` and is signed with the automatically generated Android debug key. From the monorepo root:

```powershell
adb install .\mobile_app\app\build\outputs\apk\debug\app-debug.apk
```

Grant SMS and notification permissions on the device. For a release build, use a user-owned release keystore and signing configuration; no signing credentials are included. Uninstall with `adb uninstall ai.spamshield.mobile`.

For a reproducible ONNX/model export from the existing local checkpoints, install python -m pip install -e ".[mobile-export]" and run python scripts/export_android_models.py. This export script does not train or fine-tune models.
