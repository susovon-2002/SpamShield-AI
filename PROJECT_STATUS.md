# SpamShield AI Project Status

**Updated:** 2026-12-09  
**Workspace:** local project directory

## Implementation plan and result

1. Inspect the workspace, runtime, hardware, SDKs, and supplied datasets — complete.
2. Safely stage and inventory the supplied datasets without modifying originals — complete; 16 tabular source files inventoried, no extraction errors.
3. Normalize SMS, email, and URL data separately; deduplicate and create leakage-aware splits — complete for compatible labeled sources.
4. Generate dataset and exploratory reports, train and evaluate local models — complete; see `reports/` and `docs/evaluation.md`.
5. Implement local inference, SQLite storage, Windows dashboard, and IMAP-over-TLS email monitoring — implemented with tested credential setup and mocked protocol verification; real mailbox was not available for integration testing.
6. Repair and package Android local SMS inference using the existing trained ML and DL models — implemented; real device testing and default-SMS-role qualification remain.
7. Run checks, build packages, document limits — complete for the available test/build environment.

## Environment

- Windows 11 Home Single Language, x64, build 26300; Python 3.14.3 and 3.11.
- AMD Ryzen 5 7430U (6 cores / 12 threads), 16 GB RAM; integrated AMD Radeon graphics, no CUDA-capable GPU.
- Java 17 and Android SDK/platform tools installed. No Android device attached. Flutter and system Gradle are not on PATH; the Android script uses its pinned temporary Gradle installation.
- The supplied source datasets were kept in local Downloads and were not modified. Local source paths are not included in this repository.

## Data and reports

- Safe archive extraction supports nested archives and blocks path traversal, unsafe links, and excessive decompression. Inventory: 16 tabular files, zero extraction errors.
- The two `nlp_cleaned_data*.csv` files are Git LFS pointer stubs; their data payloads were unavailable. `phishing_messages.csv` and `phishing_campaigns.csv` lack usable label columns and were not trained. A 630 MiB `df.csv` with ambiguous generic `label,text` schema was inventoried and excluded rather than guessed.
- Compatible, task-specific deduplicated data: SMS 141,607; email 30,101; URL 235,316; total 407,024 samples. SMS, email, and URL tasks remain separate; campaign/group-aware split intersections were checked and were zero.
- Reports include `reports/dataset_inventory.csv`, `dataset_analysis.json/html`, `schema_detection.json`, preprocessing and EDA outputs, model comparison/metrics, evaluation HTML, best-model summary, and deployed model cards. The UCI PhiUSIIL URL dataset was mapped using its documented label definitions and CC BY 4.0 license.
- Raw originals remain in Downloads; staged and processed files are project-local.

## Models and held-out results

Word/character TF-IDF baselines trained: MultinomialNB, ComplementNB, LogisticRegression, calibrated LinearSVC, and SGD log-loss. Best selected model for each task is calibrated LinearSVC. Training was run on CPU in low-memory mode, limiting SMS and URL fit rows to 50,000; email fit used 21,054 rows. Group-aware validation selected each model before the held-out test evaluation.

| Task | Test accuracy | Test macro-F1 | Default FPR / FNR | Validation-calibrated quarantine threshold: test FPR / harmful recall / precision | CPU inference latency |
|---|---:|---:|---:|---:|---:|
| SMS (3 classes) | 81.22% | 0.8372 | 14.49% / 23.49% | 0.9014: 0.65% / 28.82% / 97.29% | 2.27 ms/message |
| Email (binary) | 99.22% | 0.9922 | 1.02% / 0.51% | 0.8169: 0.41% / 98.39% / 99.53% | 6.18 ms/message |
| URL (binary) | 99.72% | 0.9972 | 0.035% / 0.60% | 0.1111: 0.43% / 99.60% / 99.43% | 1.83 ms/URL |

Threshold metrics are dataset-specific and must not be interpreted as guarantees on live traffic. SMS quarantine recall is intentionally low at the selected low-FPR operating point. No independent external real-world test set was available, so the held-out results are within-dataset estimates.

Also trained a compact CPU TextCNN research model (3 epochs; test accuracy 76.13%, macro-F1 0.7860); it was not selected as the primary classifier. No pretrained transformer weights were downloaded or fine-tuned. The Android bundle reuses that checkpoint as ONNX plus the existing SGD TF-IDF model. Python mobile-export probabilities matched scikit-learn within 5.96e-8 and labels agreed on 200 held-out samples; ONNX logits matched PyTorch within 2.38e-6 and probabilities within 3.58e-7 on 200 samples. Equal-weight hybrid voting scored lower (80.45% accuracy / 0.8231 macro-F1) than the mobile ML model (81.00% / 0.8333), so ML remains the primary decision model and TextCNN is available as a separate local prediction. These export checks do not replace Android runtime/device validation. The compressed ML asset is about 3.64 MB; ONNX TextCNN is about 10.44 MB.

## Applications and artifacts

- **Windows:** Tk dashboard, local SQLite, Windows Credential Manager for IMAP secrets, DPAPI-protected sender/subject metadata, explicit Test Connection before save, validated IMAP TLS polling, trusted/blocked sender lists, quarantine review/restore. Gmail defaults to imap.gmail.com:993 using SSL/TLS; App Password formatting spaces are removed. Authentication failure disables the account and stops retries; temporary network failures use exponential backoff to 5 minutes. Monitor-only is the default; quarantine is opt-in and uses IMAP UID MOVE when supported. Monitoring stops when the dashboard closes; no tray/autostart behavior is implemented. Packaged local models operate without an inference service.
- **Android:** Native Kotlin SMS receiver, multipart reconstruction, duplicate-processing prevention, background-thread local inference using the bundled SGD ML model and TextCNN ONNX model, local SQLite prediction history, launch-time model-load/inference self-tests, and local alerts; no Internet permission or model download. On this non-default receiver path the app classifies and alerts; it does not block, move, or restore SMS. Android reserves full inbox delivery/provider write behavior for a qualifying default SMS app, which must also implement SMS/MMS handling. No device was attached to confirm actual SMS receipt or runtime parity.
- **Windows executable:** `dist/SpamShieldAI.exe` (72,816,962 bytes). Rebuilt after the IMAP changes with PyInstaller using an isolated pinned build environment. Packaged `--self-test` exited 0 and logged `OK`.
- **Android debug APK:** `mobile_app/app/build/outputs/apk/debug/app-debug.apk` (64,734,057 bytes). `assembleDebug` succeeded, required model assets are bundled, and APK v2 signature was verified. This is debug-signed; no release key, release APK, AAB, or installer was produced.
- Useful entry points: `README.md`, `docs/architecture.md`, `docs/security-privacy.md`, `docs/evaluation.md`, `mobile_app/README.md`; setup, test, Windows-build, and Android-build scripts are under `scripts/`.

## Verification

- `python -m pytest -q`: 19 passed, including mocked IMAP behavior and Android model-bundle/parity-report checks.
- `python -m compileall -q spamshield scripts tests`: passed.
- Packaged Windows executable `--self-test`: exit code 0; log `OK`.
- Windows Credential Manager dummy-secret write/read/delete smoke check: passed; temporary dummy credential was removed.
- Android `scripts/build_android.ps1`: `BUILD SUCCESSFUL`; APK v2 verification passed.
- Data archive inventory: 16 tabular source files; zero extraction errors.
- Live IMAP provider integration, actual email movement/restoration, real Android SMS receipt, permission-denial/restart behavior on device, and packaged app GUI interaction were not tested because no account/device was provided.

## Known limits and next work

- Live email account setup and actual IMAP folder behavior need verification using the new Test Connection button with a user-authorized account. Provider authentication policies vary; MFA/OAuth is not bypassed. Gmail OAuth is not implemented; password-based login depends on an App Password being permitted for that account.
- The deployed local email model is ML. The project's TextCNN was trained on SMS and is not appropriate for email; no email DL model was trained or deployed.
- Android inbox filtering, quarantine, and restoration still need a complete default SMS/MMS client, role grant, and device validation. The current app provides incoming-message classification, alerts, and local history only.
- Windows app currently monitors only while its dashboard stays open; tray, startup, installer, and full background-service behavior are not implemented.
- Independent real-world evaluation, broad language coverage validation, on-device ONNX runtime parity, Android App Bundle/release signing, and browser extension are not complete.
- Monitor-only remains the safe default. No messages are permanently deleted. No external inference APIs or inference servers are used.
