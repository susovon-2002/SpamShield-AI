"""Local SQLite storage and simple dashboard queries."""
from __future__ import annotations

import json
import base64
import os
import sys
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if getattr(sys, "frozen", False):
    DB_PATH = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "SpamShieldAI" / "spamshield.sqlite3"
else:
    DB_PATH = ROOT / "data" / "spamshield.sqlite3"


class Database:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._migrate()

    def connect(self):
        @contextmanager
        def _managed():
            conn = sqlite3.connect(self.path, timeout=15)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA journal_mode=WAL")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        return _managed()

    def _migrate(self):
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, source TEXT NOT NULL, sender TEXT, subject TEXT,
              snippet TEXT, label TEXT, risk REAL, reasons_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
              external_uid TEXT, quarantined INTEGER NOT NULL DEFAULT 0, restored_at TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_uid ON messages(source, external_uid) WHERE external_uid IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_messages_created ON messages(created_at DESC);
            CREATE TABLE IF NOT EXISTS email_accounts(id INTEGER PRIMARY KEY, address TEXT NOT NULL UNIQUE,
              host TEXT NOT NULL, port INTEGER NOT NULL DEFAULT 993, folder TEXT NOT NULL DEFAULT 'INBOX',
              credential_blob BLOB, enabled INTEGER NOT NULL DEFAULT 0, poll_seconds INTEGER NOT NULL DEFAULT 60,
              connection_status TEXT NOT NULL DEFAULT 'Disconnected', last_error TEXT);
            CREATE TABLE IF NOT EXISTS detection_history(id INTEGER PRIMARY KEY, message_id INTEGER REFERENCES messages(id),
              model_version TEXT, latency_ms REAL, decision TEXT, detail_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS quarantined_messages(message_id INTEGER PRIMARY KEY REFERENCES messages(id),
              quarantine_folder TEXT, original_folder TEXT, original_uid TEXT, status TEXT NOT NULL DEFAULT 'candidate',
              email_account_id INTEGER, source_message_id TEXT);
            CREATE TABLE IF NOT EXISTS blocked_senders(sender TEXT PRIMARY KEY, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS trusted_senders(sender TEXT PRIMARY KEY, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS user_feedback(id INTEGER PRIMARY KEY, message_id INTEGER REFERENCES messages(id),
              feedback TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS model_versions(id INTEGER PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL,
              path TEXT NOT NULL, sha256 TEXT, metadata_json TEXT NOT NULL DEFAULT '{}', active INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS application_settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS audit_logs(id INTEGER PRIMARY KEY, action TEXT NOT NULL, detail_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);
            INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES(1, CURRENT_TIMESTAMP);
            INSERT OR IGNORE INTO application_settings(key,value) VALUES('mode','monitor-only');
            INSERT OR IGNORE INTO application_settings(key,value) VALUES('auto_quarantine','false');
            """)
            for column, declaration in (("email_account_id", "INTEGER"), ("source_message_id", "TEXT")):
                try:
                    db.execute(f"ALTER TABLE quarantined_messages ADD COLUMN {column} {declaration}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
            for column, declaration in (("connection_status", "TEXT NOT NULL DEFAULT 'Disconnected'"),
                                        ("last_error", "TEXT")):
                try:
                    db.execute(f"ALTER TABLE email_accounts ADD COLUMN {column} {declaration}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise

    def add_detection(self, source: str, sender: str | None, subject: str | None, snippet: str | None,
                      result: dict, external_uid: str | None = None) -> int | None:
        now = datetime.now(timezone.utc).isoformat()
        # Keep only a short preview; never retain full message bodies by default.
        # Do not retain message bodies. Protect identifying metadata with the current Windows user key.
        from .credentials import protect
        def seal(value):
            if not value:
                return None
            return "dpapi:" + base64.b64encode(protect(value[:512])).decode("ascii")
        sender, subject = seal(sender), seal(subject)
        snippet = None
        with self.connect() as db:
            cur = db.execute("""INSERT OR IGNORE INTO messages(source,sender,subject,snippet,label,risk,reasons_json,created_at,external_uid)
             VALUES(?,?,?,?,?,?,?,?,?)""", (source, sender, subject, snippet, result.get("label"), result.get("risk"),
             json.dumps(result.get("reasons", [])), now, external_uid))
            if cur.rowcount == 0:
                return None
            mid = int(cur.lastrowid)
            db.execute("INSERT INTO detection_history(message_id,model_version,latency_ms,decision,detail_json,created_at) VALUES(?,?,?,?,?,?)",
                       (mid, result.get("model_version"), result.get("latency_ms"), result.get("action"), json.dumps(result), now))
            db.execute("INSERT INTO audit_logs(action,detail_json,created_at) VALUES(?,?,?)", ("classification", json.dumps({"id": mid, "source": source}), now))
            return mid

    def stats(self) -> dict:
        with self.connect() as db:
            row = db.execute("""SELECT COUNT(*) total,
               SUM(CASE WHEN label='spam' THEN 1 ELSE 0 END) spam,
               SUM(CASE WHEN label='phishing' THEN 1 ELSE 0 END) phishing,
               SUM(CASE WHEN quarantined=1 THEN 1 ELSE 0 END) quarantined,
               SUM(CASE WHEN label='legitimate' THEN 1 ELSE 0 END) legitimate FROM messages""").fetchone()
            recent = db.execute("SELECT created_at,source,sender,subject,label,risk,snippet FROM messages ORDER BY id DESC LIMIT 20").fetchall()
            models = db.execute("SELECT name,version,path FROM model_versions WHERE active=1").fetchall()
        def unseal(value):
            if not value or not value.startswith("dpapi:"):
                return value
            try:
                from .credentials import unprotect
                return unprotect(base64.b64decode(value[6:]))
            except Exception:
                return "[protected]"
        rows = [dict(x) for x in recent]
        for item in rows:
            item["sender"] = unseal(item["sender"])
            item["subject"] = unseal(item["subject"])
            item["snippet"] = unseal(item["snippet"])
        return {"total": row["total"] or 0, "spam": row["spam"] or 0, "phishing": row["phishing"] or 0,
                "quarantined": row["quarantined"] or 0, "legitimate": row["legitimate"] or 0,
                "recent": rows, "models": [dict(x) for x in models]}

    def setting(self, key: str, default: str = "") -> str:
        with self.connect() as db:
            row = db.execute("SELECT value FROM application_settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str):
        with self.connect() as db:
            db.execute("INSERT INTO application_settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def message_id_for_uid(self, external_uid: str) -> int | None:
        with self.connect() as db:
            row = db.execute("SELECT id FROM messages WHERE source='email' AND external_uid=?", (external_uid,)).fetchone()
        return int(row[0]) if row else None

    def audit(self, action: str, details: dict):
        from datetime import datetime, timezone
        with self.connect() as db:
            db.execute("INSERT INTO audit_logs(action,detail_json,created_at) VALUES(?,?,?)",
                       (action, json.dumps(details), datetime.now(timezone.utc).isoformat()))

    def mark_quarantined(self, message_id: int, account_id: int, original_folder: str, source_message_id: str | None):
        with self.connect() as db:
            db.execute("UPDATE messages SET quarantined=1 WHERE id=?", (message_id,))
            db.execute("""INSERT INTO quarantined_messages(message_id,quarantine_folder,original_folder,original_uid,status,email_account_id,source_message_id)
                          VALUES(?,?,?,?,?,?,?) ON CONFLICT(message_id) DO UPDATE SET status='quarantined'""",
                       (message_id, "SpamShield_Quarantine", original_folder, None, "quarantined", account_id, source_message_id))

    def quarantine_records(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("""SELECT q.message_id,q.email_account_id,q.original_folder,q.source_message_id,
                                     m.sender,m.subject,m.created_at,m.risk,m.label
                              FROM quarantined_messages q JOIN messages m ON m.id=q.message_id
                              WHERE q.status='quarantined' ORDER BY m.created_at DESC""").fetchall()
        def unseal(value):
            if not value or not value.startswith("dpapi:"):
                return value
            try:
                import base64
                from .credentials import unprotect
                return unprotect(base64.b64decode(value[6:]))
            except Exception:
                return "[protected]"
        result = [dict(row) for row in rows]
        for row in result:
            row["sender"] = unseal(row["sender"])
            row["subject"] = unseal(row["subject"])
        return result

    def mark_restored(self, message_id: int):
        with self.connect() as db:
            db.execute("UPDATE messages SET quarantined=0,restored_at=CURRENT_TIMESTAMP WHERE id=?", (message_id,))
            db.execute("UPDATE quarantined_messages SET status='restored' WHERE message_id=?", (message_id,))
