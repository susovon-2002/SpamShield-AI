from __future__ import annotations

import tempfile
import zipfile
import gzip
import json
from email.message import EmailMessage
from pathlib import Path
import os

import pytest

from spamshield.datasets import extract_archive
from spamshield.database import Database
from spamshield.email_monitor import _body
from spamshield.email_monitor import (
    AuthenticationError, ImapMonitor, TemporaryNetworkError, _account_password,
    _make_client, verify_connection,
    validate_account,
)
from spamshield.inference import LocalDetector, indicators
from spamshield.preprocess import clean_text, norm_label, _group_key


def test_zip_extraction_is_contained_and_refuses_traversal(tmp_path):
    source = tmp_path / "safe.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("nested/data.csv", "text,label\nhello,ham\n")
    dest = tmp_path / "out"
    created = extract_archive(source, dest)
    assert len(created) == 1
    assert (dest / "nested" / "data.csv").read_text() == "text,label\nhello,ham\n"

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../outside.txt", "bad")
    with pytest.raises(ValueError):
        extract_archive(bad, tmp_path / "bad-out")
    assert not (tmp_path / "outside.txt").exists()


def test_labels_keep_numeric_semantics_and_normalize_observed_words():
    assert norm_label("ham", "sms.csv") == "legitimate"
    assert norm_label("smishing", "dataset.csv") == "phishing"
    assert norm_label(1, "PhiUSIIL.csv") == "legitimate"
    assert norm_label(0, "PhiUSIIL.csv") == "phishing"
    assert norm_label(None) is None


def test_preprocessing_preserves_security_indicators():
    value = clean_text("  Verify <b>now</b>: https://xn--example.test/pay?x=1  ")
    assert "https://xn--example.test/pay?x=1" in value
    flags = indicators(value + " \u202e")
    assert any("link" in reason.lower() for reason in flags)
    assert any("unicode" in reason.lower() for reason in flags)


def test_group_key_collapses_campaign_variants():
    assert _group_key("Claim prize at https://one.test/123; call 5551234567") == _group_key("Claim prize at https://two.test/456; call 5557654321")


def test_database_uses_parameterized_insert_and_real_stats(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    rid = db.add_detection("email", "a@example.test", "subject", "preview", {"label": "spam", "risk": .91, "reasons": ["local"]}, "uid:1")
    assert rid is not None
    assert db.add_detection("email", "a@example.test", "subject", "preview", {"label": "spam", "risk": .91}, "uid:1") is None
    stats = db.stats()
    assert stats["total"] == 1 and stats["spam"] == 1
    with db.connect() as conn:
        stored = conn.execute("SELECT sender FROM messages WHERE id=?", (rid,)).fetchone()[0]
    assert stored.startswith("dpapi:")
    assert stats["recent"][0]["sender"] == "a@example.test"


def test_missing_model_never_returns_a_prediction(tmp_path):
    result = LocalDetector("sms", tmp_path / "missing.joblib").classify("test message")
    assert result["label"] is None
    assert result["action"] == "unavailable"


def test_email_parser_extracts_plain_text_and_skips_attachments():
    msg = EmailMessage()
    msg.set_content("Please review https://example.test")
    msg.add_attachment(b"payload", maintype="application", subtype="octet-stream", filename="unsafe.bin")
    body = _body(msg)
    assert "Please review" in body
    assert "payload" not in body


def test_gmail_account_validation_and_app_password_normalization():
    config = validate_account(" person@gmail.com ", "imap.gmail.com", "993", "INBOX", "abcd efgh ijkl mnop")
    assert config == ("person@gmail.com", "imap.gmail.com", 993, "INBOX", "abcdefghijklmnop")
    with pytest.raises(ValueError, match="full email"):
        validate_account("person", "imap.gmail.com", 993, "INBOX", "abcdefghijklmnop")
    with pytest.raises(ValueError, match="port 993"):
        validate_account("person@gmail.com", "imap.gmail.com", 143, "INBOX", "abcdefghijklmnop")
    with pytest.raises(ValueError, match="16 characters"):
        validate_account("person@gmail.com", "imap.gmail.com", 993, "INBOX", "short")
    with pytest.raises(ValueError, match="hostname"):
        validate_account("person@gmail.com", "https://imap.gmail.com", 993, "INBOX", "abcdefghijklmnop")


def test_imap_test_connection_uses_ssl_and_does_not_save_secret(monkeypatch):
    seen = {}

    class MockClient:
        def login(self, address, password):
            seen.update(address=address, password=password)
            return "OK", [b"logged in"]

        def select(self, folder, readonly=True):
            seen.update(folder=folder, readonly=readonly)
            return "OK", [b"0"]

        def logout(self):
            seen["logged_out"] = True

    def fake_client(host, port):
        seen.update(host=host, port=port)
        return MockClient()

    monkeypatch.setattr("spamshield.email_monitor._make_client", fake_client)
    result = verify_connection("person@gmail.com", "imap.gmail.com", 993, "INBOX", "abcd efgh ijkl mnop")
    assert "successful" in result
    assert seen == {
        "host": "imap.gmail.com", "port": 993, "address": "person@gmail.com",
        "password": "abcdefghijklmnop", "folder": "INBOX", "readonly": True,
        "logged_out": True,
    }


def test_imap_test_connection_maps_auth_failure_without_exposing_raw_error(monkeypatch):
    class MockClient:
        def login(self, *_):
            raise __import__("imaplib").IMAP4.error("[AUTHENTICATIONFAILED] Invalid credentials")

    monkeypatch.setattr("spamshield.email_monitor._make_client", lambda *_: MockClient())
    with pytest.raises(AuthenticationError, match="provider-approved app password") as exc:
        verify_connection("person@gmail.com", "imap.gmail.com", 993, "INBOX", "abcdefghijklmnop")
    assert "AUTHENTICATIONFAILED" not in str(exc.value)


def test_imap_client_uses_verified_ssl_tls(monkeypatch):
    seen = {}

    def fake_ssl_client(host, port, ssl_context, timeout):
        seen.update(host=host, port=port, verified=ssl_context.verify_mode == __import__("ssl").CERT_REQUIRED,
                    hostname=ssl_context.check_hostname, timeout=timeout)
        return object()

    monkeypatch.setattr("spamshield.email_monitor.imaplib.IMAP4_SSL", fake_ssl_client)
    _make_client("imap.gmail.com", 993)
    assert seen == {"host": "imap.gmail.com", "port": 993, "verified": True, "hostname": True, "timeout": 20}


def test_account_password_reads_credential_manager_reference_without_database_secret(tmp_path, monkeypatch):
    db = Database(tmp_path / "credentials.sqlite3")
    secret = "must-not-be-in-sqlite"
    with db.connect() as conn:
        account_id = conn.execute(
            "INSERT INTO email_accounts(address,host,port,folder,credential_blob,enabled) VALUES(?,?,?,?,?,1)",
            ("person@example.com", "imap.example.com", 993, "INBOX", b"wincred:SpamShieldAI/IMAP/person@example.com"),
        ).lastrowid
        account = conn.execute("SELECT * FROM email_accounts WHERE id=?", (account_id,)).fetchone()
    monkeypatch.setattr("spamshield.email_monitor.read_credential", lambda ref: secret if ref.startswith("wincred:") else "")
    assert _account_password(db, account) == secret
    with db.connect() as conn:
        stored = conn.execute("SELECT credential_blob FROM email_accounts WHERE id=?", (account_id,)).fetchone()[0]
    assert secret.encode() not in stored


def test_background_monitor_disables_account_after_auth_failure(tmp_path):
    db = Database(tmp_path / "imap.sqlite3")
    with db.connect() as conn:
        account_id = conn.execute(
            "INSERT INTO email_accounts(address,host,port,folder,credential_blob,enabled) VALUES(?,?,?,?,?,1)",
            ("person@example.com", "imap.example.com", 993, "INBOX", b"invalid-reference"),
        ).lastrowid

    class Detector:
        available = True

    statuses = []
    monitor = ImapMonitor(account_id, db, Detector(), statuses.append)
    monitor.scan_once = lambda: (_ for _ in ()).throw(AuthenticationError("invalid login"))
    monitor._run()
    with db.connect() as conn:
        enabled = conn.execute("SELECT enabled FROM email_accounts WHERE id=?", (account_id,)).fetchone()[0]
    assert enabled == 0
    assert monitor.stop_event.is_set()
    assert statuses and statuses[0].startswith("Authentication Failed")


def test_temporary_network_errors_use_exponential_backoff():
    class FakeStopEvent:
        def __init__(self):
            self.stopped = False
            self.delays = []

        def is_set(self):
            return self.stopped

        def set(self):
            self.stopped = True

        def wait(self, delay):
            self.delays.append(delay)
            if len(self.delays) == 3:
                self.stopped = True
            return self.stopped

    class FakeDB:
        def connect(self):
            class Context:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

                def execute(self, *_):
                    class Row:
                        def __getitem__(self, _):
                            return 30
                    return self

                def fetchone(self):
                    return (30,)
            return Context()

    class Detector:
        available = True

    event = FakeStopEvent()
    messages = []
    monitor = ImapMonitor(1, FakeDB(), Detector(), messages.append)
    monitor.stop_event = event
    calls = {"n": 0}

    def scan():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TemporaryNetworkError("offline")

    monitor.scan_once = scan
    monitor._run()
    assert event.delays == [5, 10, 30]
    assert calls["n"] == 3


def test_android_mobile_model_asset_is_complete_and_calibrated():
    root = Path(__file__).resolve().parents[1]
    asset = root / "mobile_app/app/src/main/assets/sms_model.bin"
    with gzip.open(asset, "rt", encoding="utf-8") as stream:
        model = json.load(stream)
    assert model["format"] == "spamshield-tfidf-linear-v1"
    assert model["classes"] == ["legitimate", "phishing", "spam"]
    assert model["quarantine_threshold_calibrated"] is True
    assert 0.0 < model["quarantine_threshold"] < 1.0
    assert [branch["kind"] for branch in model["branches"]] == ["word", "char"]


def test_android_textcnn_onnx_export_has_numerical_parity():
    root = Path(__file__).resolve().parents[1]
    artifact = root / "mobile_app/app/src/main/assets/sms_textcnn.onnx"
    report = root / "reports/evaluation/android_model_bundle.json"
    if not artifact.exists() or not report.exists():
        pytest.skip("Android ONNX export has not been generated")
    values = json.loads(report.read_text(encoding="utf-8"))
    assert values["onnx_test_sample_count"] == 200
    assert values["onnx_max_logit_abs_error"] <= 1e-4
    assert values["onnx_max_probability_abs_error"] <= 1e-4
    assert values["equal_weight_vote_tested_not_selected"]["macro_f1"] < values["mobile_ml"]["macro_f1"]


def test_group_splits_have_no_campaign_overlap():
    root = Path(__file__).resolve().parents[1] / "datasets" / "splits"
    if not (root / "sms_train.parquet").exists():
        pytest.skip("dataset splits have not been generated")
    import pandas as pd
    for kind in ("sms", "email", "url"):
        groups = [set(pd.read_parquet(root / f"{kind}_{name}.parquet", columns=["group_id"]).group_id.astype(str))
                  for name in ("train", "validation", "test")]
        assert not (groups[0] & groups[1])
        assert not (groups[0] & groups[2])
        assert not (groups[1] & groups[2])


def test_textcnn_weights_only_runtime_if_trained():
    root = Path(__file__).resolve().parents[1]
    if not (root / "models/desktop/sms_textcnn_state.pt").exists():
        pytest.skip("TextCNN model has not been trained")
    from spamshield.deep_learning import TextCNNRuntime
    result = TextCNNRuntime().classify("Your package is arriving tomorrow")
    assert result["label"] in {"legitimate", "spam", "phishing"}
    assert result["confidence"] > 0


@pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI is required")
def test_dpapi_round_trip():
    from spamshield.credentials import protect, unprotect
    assert unprotect(protect("local-test-secret")) == "local-test-secret"
