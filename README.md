# SpamShield AI

Local-first spam and phishing detection project for Windows and Android. Dataset handling and inference are designed to run locally. Email monitoring uses IMAP over TLS; the app does not use an AI API or upload message contents.

## Current state

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for verified environment details, actual dataset/model status, test results, and blockers. This project does not claim protection is active until a trained model is installed, email monitoring is configured, or the Android app is installed with the required role and permissions.

Measured model results and evaluation limits are in [docs/evaluation.md](docs/evaluation.md).

## Quick start (Windows)

Use Python 3.14 (the inspected environment has the training dependencies) or install dependencies from `requirements.txt`:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spamshield.cli inventory
python -m spamshield.cli prepare
python -m spamshield.cli train --profile low-memory
python -m spamshield.cli train-dl --epochs 3 --profile low-memory
python -m spamshield.cli app
```

`inventory` safely extracts supported archives under `datasets/extracted` and writes reports. It never runs dataset contents and does not overwrite source files. `prepare` identifies schemas and creates separate SMS/email/URL outputs and grouped splits. `train` only trains on compatible, labeled data and reports measured results. No synthetic training records are generated.

The optional `train-dl` command trains a compact CPU TextCNN from scratch. It does not download pretrained weights. Install the optional research dependency with `python -m pip install -e ".[research]"` if PyTorch is not already installed.

## Email monitoring

The desktop app supports standard IMAP over TLS when a user configures and tests an account. Use Configure IMAP account → Test Connection → Save account → Start monitor. Gmail defaults to imap.gmail.com, port 993, SSL/TLS. Enter the full email address and a Google App Password; spaces shown in the App Password are removed. The app stores new credentials in Windows Credential Manager and never logs them. Gmail App Passwords require Google 2-Step Verification and may be unavailable for some managed or protected accounts. This app supports password-based IMAP login, not Google OAuth; do not weaken provider security settings. See docs/email-setup.md. Authentication failures stop monitoring and disable that account; temporary network failures use exponential backoff. Automatic folder moves are disabled by default. No real account has been connected or tested in this workspace.

The packaged Windows executable is `dist/SpamShieldAI.exe`. Start it by double-clicking or run `.\dist\SpamShieldAI.exe` in PowerShell. It contains the trained local models and does not require a Python installation. The SQLite database is stored in `%LOCALAPPDATA%\SpamShieldAI`. Email monitoring runs while the dashboard is open; closing the window stops monitoring. Automatic quarantine is opt-in and only moves messages when the IMAP server supports `UID MOVE`.

## Android

The native Android app bundles the locally trained SMS ML model and a TextCNN ONNX model. It self-tests both models at launch, processes authorized incoming SMS in the background, displays prediction history, and sends local alerts. It does not require internet connectivity for inference. See [mobile_app/README.md](mobile_app/README.md) for model metrics and Android filtering limits.

## Privacy

Message inference is local. Raw message bodies are not retained by default. Dataset and model files are local. Never load model artifacts from untrusted sources: Python model serialization can execute code when loaded.
