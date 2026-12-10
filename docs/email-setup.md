# Email account setup

SpamShield connects directly to the mailbox with IMAP over certificate-validated SSL/TLS. Email fetch, classification, and optional quarantine happen from the desktop app; the classifier uses the local email model. No email AI or reputation service is contacted. Configuring an account does create an external network connection to the mail provider.

The available deployed email classifier is the trained local ML model. The project's compact TextCNN was trained for SMS, not email, so it is not applied to email. No email deep-learning model was trained or deployed; using one here would require a separate justified training/evaluation run.

## Gmail

1. Confirm that IMAP access is available for the account and that the account owner or Workspace administrator permits it.
2. Turn on Google 2-Step Verification if the account is eligible for App Passwords.
3. Open Google Account security settings and create a unique App Password for SpamShield. Google may not offer App Passwords for accounts protected by Advanced Protection, some security-key-only configurations, or some managed work/school accounts.
4. In SpamShield, choose **Configure IMAP account**. Enter the full email address, imap.gmail.com, port 993, folder INBOX, and the App Password. If Google displays the password in groups, spaces are removed by SpamShield.
5. Click **Test Connection**. A successful test checks login and opens the selected folder read-only. The test does not save the secret.
6. Click **Save account** only after the test succeeds. The secret is then placed in the current Windows user's Credential Manager. Click **Start monitor** when you want periodic checks to begin.

Google requires 2-Step Verification for App Passwords and recommends the more secure “Sign in with Google” when an app supports it. SpamShield currently does not implement Google OAuth, so accounts that disallow password-based IMAP cannot connect. Google may revoke App Passwords after an account password change; create and test a new App Password in that case. Do not turn off account protections to enable a connection.

Official references: [Google App Passwords](https://support.google.com/accounts/answer/185833) and [Gmail IMAP setup guidance](https://support.google.com/mail/answer/7126229).

## Other providers

Use the exact IMAP hostname and SSL/TLS port documented by the provider, plus a provider-approved app password if required. SpamShield accepts SSL/TLS IMAP (implicit TLS), validates the hostname and mailbox fields, and does not support OAuth/SASL XOAUTH2 yet. Microsoft 365/Outlook, Yahoo, iCloud, and managed domains may require OAuth or administrator-enabled IMAP; basic password authentication may be disabled. SpamShield will not bypass those policies.

## Connection states and retries

- **Connected**: TLS login and the selected folder opened successfully.
- **Monitoring Active**: a poll completed; the dashboard continues periodic polling (60 seconds by default, with a 30-second minimum).
- **Disconnected**: a temporary network problem occurred. Retries wait 5, 10, 20, 40 seconds and continue doubling up to 5 minutes.
- **Authentication Failed**: the provider rejected the credentials. SpamShield disables that account and stops retrying. Edit the account, test corrected credentials, then save and start monitoring again.

Credentials must pass Test Connection before saving. A failed test leaves the account unsaved. Secrets are stored in Windows Credential Manager; SQLite stores only a target reference. Older DPAPI-protected account secrets are migrated to Credential Manager on first successful use. Credentials and raw IMAP error payloads are not written to logs.

Monitoring uses periodic IMAP polling (not IDLE). Duplicate email processing is prevented by the account/folder/UID uniqueness constraint. Automatic quarantine is off by default and uses IMAP MOVE only when supported; restoration returns a message to the source folder. No message is permanently deleted.

## Testing

The automated suite uses mocked IMAP clients for successful login, rejected credentials, Gmail settings, password normalization, and retry/stop behavior. A real connection test must be run by the account owner from the app using a provider-approved credential. Never paste an App Password into chat or a source/configuration file.
