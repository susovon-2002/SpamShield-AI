# Security and privacy notes

- Dataset files and incoming messages are treated as untrusted data.
- The app never visits extracted links and does not execute attachments.
- SQLite operations use bound parameters. Detection history keeps a classification and short metadata only; message bodies are not retained. On Windows, sender and subject fields are protected with user-scoped DPAPI.
- Desktop IMAP uses certificate-validated SSL/TLS through Python's IMAP4_SSL on the configured implicit-TLS port (Gmail defaults to imap.gmail.com:993). A connection must pass the explicit Test Connection step before the account can be saved/enabled for monitoring.
- New IMAP secrets are stored in the current Windows user's Credential Manager as generic credentials. SQLite contains only a Credential Manager target reference. Existing DPAPI-protected account secrets are migrated to Credential Manager when next used. Credentials and raw server exceptions are never written to logs.
- Gmail App Password formatting spaces are removed before authentication; no other characters are changed. Authentication rejection disables the account and stops automatic attempts until the user edits, tests, and saves it again. Temporary network failures retry with exponential backoff capped at five minutes.
- Gmail basic IMAP login uses the full email address and a provider-approved App Password. This application does not implement Google OAuth / Sign in with Google; use is subject to Google account and Workspace administrator policies. Do not disable provider security controls to make login work.
- No external classification or reputation APIs, telemetry, or remote model downloads are part of normal inference.
- Python `joblib` artifacts use pickle-based serialization. Only load model files produced by the local SpamShield training workflow; do not open untrusted model artifacts.
- Desktop email quarantine is opt-in and moves high-confidence candidates to an IMAP quarantine folder where server MOVE support is available; restoration returns them to the original folder. Messages are never permanently deleted. Android SMS quarantine is not implemented.
- The Android app has no internet permission. OS-level app storage encryption depends on device configuration.
