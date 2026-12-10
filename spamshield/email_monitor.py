"""TLS IMAP polling monitor. No account moves occur unless explicitly enabled."""
from __future__ import annotations

import email
import imaplib
import re
import socket
import ssl
import threading
import time
from email.utils import parseaddr
from email import policy
from email.header import decode_header, make_header
from email.parser import BytesParser
from html import unescape

from .credentials import read_credential, store_credential, unprotect
from .database import Database
from .inference import LocalDetector

TAG_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
MAX_MESSAGE_BYTES = 5 * 1024 * 1024
QUARANTINE_FOLDER = "SpamShield_Quarantine"
EMAIL_RE = re.compile(r"(?i)^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+$")
HOST_RE = re.compile(r"(?i)^(?=.{1,253}$)[A-Z0-9](?:[A-Z0-9.-]*[A-Z0-9])?$")


class AuthenticationError(RuntimeError):
    """Provider rejected the configured credentials; do not retry automatically."""


class TemporaryNetworkError(RuntimeError):
    """A transient DNS, socket, TLS, or IMAP server failure."""


def validate_account(address: str, host: str, port: int | str, folder: str, password: str):
    address, host, folder = address.strip(), host.strip().lower(), folder.strip()
    if not EMAIL_RE.fullmatch(address):
        raise ValueError("Enter the full email address, such as name@example.com.")
    labels = host.split(".")
    if (not HOST_RE.fullmatch(host) or len(labels) < 2 or
            any(not re.fullmatch(r"(?i)[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?", label) for label in labels)):
        raise ValueError("Enter a valid IMAP server hostname without a URL or spaces.")
    try:
        port = int(port)
    except (TypeError, ValueError):
        raise ValueError("The TLS port must be a number (usually 993).") from None
    if not 1 <= port <= 65535:
        raise ValueError("The TLS port must be between 1 and 65535.")
    if not folder or any(ord(c) < 32 for c in folder):
        raise ValueError("Enter a valid mailbox folder name.")
    if not password or not password.strip():
        raise ValueError("Enter the provider-supported IMAP password or app password.")
    if host == "imap.gmail.com" and port != 993:
        raise ValueError("Gmail IMAP requires imap.gmail.com on SSL/TLS port 993.")
    # Gmail App Passwords are commonly displayed in four-character groups.
    # Remove only formatting whitespace; no other characters are changed.
    password = "".join(password.split()) if host == "imap.gmail.com" else password
    if host == "imap.gmail.com" and len(password) != 16:
        raise ValueError("A Gmail App Password should contain 16 characters. Remove only the displayed grouping spaces.")
    return address, host, port, folder, password


def _is_auth_failure(exc: Exception) -> bool:
    text = str(exc).upper()
    return any(token in text for token in ("AUTHENTICATIONFAILED", "AUTHENTICATION FAILED", "INVALID CREDENTIAL", "LOGIN FAILED", "AUTHENTICATE FAILED"))


def _friendly_connection_error(exc: Exception) -> Exception:
    if isinstance(exc, AuthenticationError) or _is_auth_failure(exc):
        return AuthenticationError("Authentication failed. Check the full email address and provider-approved app password; for Gmail, use a 16-character App Password with IMAP enabled. Monitoring was stopped to avoid repeated login attempts.")
    if isinstance(exc, (OSError, socket.error, TimeoutError, ssl.SSLError, imaplib.IMAP4.abort)):
        return TemporaryNetworkError("Could not reach the IMAP server. Check the network/server settings; SpamShield will retry with increasing delays.")
    if isinstance(exc, imaplib.IMAP4.error):
        return RuntimeError("The IMAP server rejected the request. Check the mailbox folder and provider IMAP settings.")
    return RuntimeError("Email monitoring encountered an unexpected error. Check the account settings and local logs.")


def _make_client(host: str, port: int):
    try:
        return imaplib.IMAP4_SSL(host, port, ssl_context=ssl.create_default_context(), timeout=20)
    except (OSError, socket.error, TimeoutError, ssl.SSLError, imaplib.IMAP4.abort) as exc:
        raise _friendly_connection_error(exc) from None


def verify_connection(address: str, host: str, port: int | str, folder: str, password: str) -> str:
    """Test a TLS IMAP login without saving the supplied credential."""
    address, host, port, folder, password = validate_account(address, host, port, folder, password)
    client = None
    try:
        client = _make_client(host, port)
        try:
            status, _ = client.login(address, password)
        except (imaplib.IMAP4.error, OSError, socket.error, TimeoutError, ssl.SSLError) as exc:
            raise _friendly_connection_error(exc) from None
        if status != "OK":
            raise AuthenticationError("Authentication failed. Check your full email address and provider-approved app password.")
        try:
            status, _ = client.select(folder, readonly=True)
            if status != "OK":
                raise ValueError("Login succeeded, but the selected mailbox folder could not be opened. Check the folder name.")
        finally:
            try:
                client.logout()
            except Exception:
                pass
        return "Connection successful. The credential was not saved."
    except (AuthenticationError, TemporaryNetworkError, ValueError):
        raise
    except Exception as exc:
        raise _friendly_connection_error(exc) from None


def _header(msg, name: str) -> str:
    value = msg.get(name, "")
    try:
        return str(make_header(decode_header(value)))[:512]
    except Exception:
        return str(value)[:512]


def _body(msg) -> str:
    parts = msg.walk() if msg.is_multipart() else [msg]
    chunks = []
    for part in parts:
        if part.get_content_disposition() == "attachment":
            continue
        typ = part.get_content_type()
        if typ not in {"text/plain", "text/html"}:
            continue
        try:
            content = part.get_content()
        except Exception:
            payload = part.get_payload(decode=True) or b""
            content = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        if typ == "text/html":
            content = TAG_RE.sub(" ", unescape(str(content)))
        chunks.append(str(content))
        if sum(map(len, chunks)) > 200_000:
            break
    return " ".join(chunks)[:200_000]


class ImapMonitor:
    def __init__(self, account_id: int, database: Database, detector: LocalDetector, on_status=None):
        self.account_id = account_id
        self.db = database
        self.detector = detector
        self.on_status = on_status or (lambda _: None)
        self.stop_event = threading.Event()
        self.thread = None

    def _set_status(self, state: str, detail: str | None = None):
        # Only sanitized, user-facing status text is persisted; never persist IMAP response payloads.
        try:
            with self.db.connect() as conn:
                conn.execute("UPDATE email_accounts SET connection_status=?,last_error=? WHERE id=?",
                             (state, detail, self.account_id))
        except Exception:
            pass
        message = state if not detail else f"{state} • {detail}"
        self.on_status(message)

    def start(self):
        if not self.detector.available:
            raise RuntimeError("A trained local email model is required before monitoring can start")
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="SpamShield-IMAP", daemon=True)
        self.thread.start()

    def stop(self):
        already_stopped = self.stop_event.is_set()
        self.stop_event.set()
        if not already_stopped:
            self._set_status("Disconnected", "Monitoring stopped")

    def _run(self):
        backoff = 5
        while not self.stop_event.is_set():
            try:
                self.scan_once()
                backoff = 5
                delay = None
            except AuthenticationError as exc:
                with self.db.connect() as conn:
                    conn.execute("UPDATE email_accounts SET enabled=0,connection_status='Authentication Failed',last_error=? WHERE id=?",
                                 (str(exc), self.account_id))
                self.on_status(f"Authentication Failed • {exc}")
                self.stop_event.set()
                return
            except TemporaryNetworkError as exc:
                delay = backoff
                self._set_status("Disconnected", f"{exc} Reconnecting in {delay}s.")
                backoff = min(backoff * 2, 300)
            except (ValueError, RuntimeError) as exc:
                self._set_status("Disconnected", str(exc))
                delay = 60
            if delay is None:
                with self.db.connect() as conn:
                    row = conn.execute("SELECT poll_seconds FROM email_accounts WHERE id=?", (self.account_id,)).fetchone()
                delay = max(30, int(row[0]) if row else 60)
            self.stop_event.wait(delay)

    def scan_once(self):
        with self.db.connect() as conn:
            account = conn.execute("SELECT * FROM email_accounts WHERE id=? AND enabled=1", (self.account_id,)).fetchone()
        if not account or not account["credential_blob"]:
            raise RuntimeError("Email account is disabled or has no protected credential")
        password = _account_password(self.db, account)
        auto_quarantine = self.db.setting("auto_quarantine", "false") == "true"
        with _make_client(account["host"], int(account["port"])) as client:
            try:
                status, _ = client.login(account["address"], password)
            except (imaplib.IMAP4.error, OSError, socket.error, TimeoutError, ssl.SSLError) as exc:
                raise _friendly_connection_error(exc) from None
            if status != "OK":
                raise AuthenticationError("The IMAP server rejected the credentials. Check the account address and app password.")
            self._set_status("Connected")
            if "\r" in account["folder"] or "\n" in account["folder"]:
                raise ValueError("Invalid IMAP folder name")
            status, _ = client.select(account["folder"], readonly=not auto_quarantine)
            if status != "OK":
                raise RuntimeError("Unable to open configured IMAP folder")
            status, data = client.uid("search", None, "UNSEEN")
            if status != "OK":
                raise RuntimeError("IMAP UID search failed")
            for uid in (data[0].split() if data and data[0] else []):
                if self.stop_event.is_set():
                    break
                status, fetched = client.uid("fetch", uid, f"(BODY.PEEK[]<0.{MAX_MESSAGE_BYTES}>)")
                if status != "OK":
                    continue
                raw = next((entry[1] for entry in fetched if isinstance(entry, tuple) and isinstance(entry[1], bytes)), b"")
                if not raw:
                    continue
                msg = BytesParser(policy=policy.default).parsebytes(raw[:MAX_MESSAGE_BYTES])
                text = (_header(msg, "Subject") + " " + _body(msg)).strip()
                from_header = _header(msg, "From")
                result = self.detector.classify(text, from_header)
                sender_key = parseaddr(from_header)[1].strip().lower() or from_header.strip().lower()
                with self.db.connect() as conn:
                    trusted = conn.execute("SELECT 1 FROM trusted_senders WHERE sender=?", (sender_key,)).fetchone() is not None
                    blocked = conn.execute("SELECT 1 FROM blocked_senders WHERE sender=?", (sender_key,)).fetchone() is not None
                moved = False
                uid_text = uid.decode("ascii", errors="ignore")
                message_id = msg.get("Message-ID", "")
                valid_message_id = bool(re.fullmatch(r"<[^<>\r\n\"]{1,255}>", message_id))
                requested_candidate = auto_quarantine and not trusted and (blocked or result.get("action") == "quarantine_candidate")
                if blocked:
                    result["reasons"] = list(dict.fromkeys(result.get("reasons", []) + ["Sender is on your manually maintained blocklist"]))
                    result["action"] = "blocked-sender"
                if not auto_quarantine:
                    result["action"] = "monitor-only"
                elif trusted:
                    result["action"] = "trusted-sender-allowed"
                elif requested_candidate and not valid_message_id:
                    result["action"] = "quarantine-unavailable: missing valid Message-ID"
                elif requested_candidate and not any(cap.upper() == b"MOVE" for cap in client.capabilities):
                    result["action"] = "quarantine-unavailable: IMAP MOVE unsupported"
                mid = self.db.add_detection("email", from_header, _header(msg, "Subject"), text, result,
                                            external_uid=f"{account['id']}:{account['folder']}:{uid_text}")
                if mid is None:
                    mid = self.db.message_id_for_uid(f"{account['id']}:{account['folder']}:{uid_text}")
                if requested_candidate and mid is not None and valid_message_id:
                    if any(cap.upper() == b"MOVE" for cap in client.capabilities):
                        client.create(QUARANTINE_FOLDER)
                        move_status, _ = client.uid("MOVE", uid, QUARANTINE_FOLDER)
                        moved = move_status == "OK"
                    if moved:
                        self.db.mark_quarantined(mid, int(account["id"]), account["folder"], message_id)
                        self.db.audit("email_quarantined", {"message_id": mid, "account_id": int(account["id"])})
                    else:
                        self.db.audit("email_quarantine_move_failed", {"message_id": mid, "account_id": int(account["id"])})
                elif requested_candidate and not valid_message_id:
                    self.db.audit("email_quarantine_skipped_missing_message_id", {"message_id": mid, "account_id": int(account["id"]) if mid else None})
        self._set_status("Monitoring Active", "IMAP over TLS; periodic polling; local classification")

    def restore(self, message_id: int) -> bool:
        """Move a quarantined email back using its Message-ID; never expunges mail."""
        record = next((r for r in self.db.quarantine_records() if r["message_id"] == message_id), None)
        if not record or not record.get("source_message_id"):
            raise ValueError("Message cannot be restored because its quarantine record or Message-ID is missing")
        source_id = record["source_message_id"]
        if not re.fullmatch(r"<[^<>\r\n\"]{1,255}>", source_id):
            raise ValueError("Stored email Message-ID is not valid for an IMAP search")
        with self.db.connect() as conn:
            account = conn.execute("SELECT * FROM email_accounts WHERE id=?", (record["email_account_id"],)).fetchone()
        if not account or not account["credential_blob"]:
            raise RuntimeError("Email account credentials are unavailable")
        with _make_client(account["host"], int(account["port"])) as client:
            try:
                client.login(account["address"], _account_password(self.db, account))
            except (imaplib.IMAP4.error, OSError, socket.error, TimeoutError, ssl.SSLError) as exc:
                raise _friendly_connection_error(exc) from None
            status, _ = client.select(QUARANTINE_FOLDER, readonly=False)
            if status != "OK":
                raise RuntimeError("Quarantine folder is unavailable on the IMAP server")
            status, data = client.uid("search", None, "HEADER", "Message-ID", f'"{source_id}"')
            if status != "OK" or not data or not data[0]:
                raise RuntimeError("Quarantined message was not found by Message-ID")
            uid = data[0].split()[-1]
            status, _ = client.uid("MOVE", uid, account["folder"])
            if status != "OK":
                raise RuntimeError("IMAP MOVE back to the original folder failed")
        self.db.mark_restored(message_id)
        return True


def _account_password(db: Database, account) -> str:
    value = account["credential_blob"]
    if not value:
        raise ValueError("No saved credential is available for this email account.")
    if isinstance(value, str):
        value = value.encode("utf-8")
    try:
        reference = value.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        reference = ""
    if reference.startswith("wincred:"):
        try:
            return read_credential(reference)
        except OSError:
            raise AuthenticationError("The saved Windows Credential Manager entry is unavailable. Reconfigure and test the account.") from None
    # One-time migration from legacy DPAPI-protected database credentials.
    try:
        secret = unprotect(value)
        new_reference = store_credential(account["address"], secret)
        with db.connect() as conn:
            conn.execute("UPDATE email_accounts SET credential_blob=? WHERE id=?", (new_reference.encode("utf-8"), account["id"]))
        return secret
    except Exception:
        raise AuthenticationError("The saved credential could not be opened. Reconfigure and test the account.") from None
