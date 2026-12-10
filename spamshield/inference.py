"""Local model inference with explicit uncertainty and deterministic indicators."""
from __future__ import annotations

import hashlib
import ipaddress
import re
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "desktop"
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
SUSPICIOUS_TERMS = ("verify your account", "urgent action", "suspended", "claim your prize", "gift card", "payment failed", "password expires")


def indicators(text: str) -> list[str]:
    reasons = []
    urls = URL_RE.findall(text or "")
    if urls:
        reasons.append(f"Contains {len(urls)} link(s); links were not opened")
    for raw in urls:
        host = raw.lower().split("//")[-1].split("/")[0].split(":")[0]
        if "xn--" in host:
            reasons.append("Link contains a punycode hostname")
        try:
            ipaddress.ip_address(host.strip("[]"))
            reasons.append("Link uses a direct IP address")
        except ValueError:
            pass
    if any(ch in text for ch in ("\u200b", "\u200c", "\u200d", "\ufeff", "\u202e")):
        reasons.append("Contains invisible or direction-control Unicode characters")
    lower = text.lower()
    hits = [term for term in SUSPICIOUS_TERMS if term in lower]
    if hits:
        reasons.append("Urgency or credential language: " + ", ".join(hits[:3]))
    if sum(1 for c in text if unicodedata.category(c) == "Cf"):
        reasons.append("Contains Unicode formatting characters")
    return list(dict.fromkeys(reasons))


class LocalDetector:
    def __init__(self, kind: str = "sms", model_path: Path | None = None):
        self.kind = kind
        self.path = model_path or MODEL_DIR / f"{kind}_text.joblib"
        self.model = None
        self.metadata = {}
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        # Model files are local build outputs. Do not load user-supplied or downloaded artifacts.
        self.model = joblib.load(self.path)
        card = ROOT / "reports" / "evaluation" / f"{self.kind}_model_card.json"
        if card.exists():
            import json
            self.metadata = json.loads(card.read_text(encoding="utf-8"))

    @property
    def available(self) -> bool:
        return self.model is not None

    def classify(self, text: str, sender: str | None = None) -> dict:
        started = time.perf_counter()
        reasons = indicators(text)
        if not self.available:
            return {"label": None, "risk": None, "confidence": None, "reasons": reasons + ["No trained local model is installed"],
                    "action": "unavailable", "model_version": None, "latency_ms": (time.perf_counter() - started) * 1000}
        label = str(self.model.predict([text])[0])
        probabilities = None
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba([text])[0]
        classes = [str(x) for x in self.model.classes_]
        confidence = float(max(probabilities)) if probabilities is not None else None
        harmful = [i for i, x in enumerate(classes) if x.lower() in {"spam", "phishing"}]
        risk = float(sum(probabilities[i] for i in harmful)) if probabilities is not None and harmful else None
        if label.lower() in {"spam", "phishing"}:
            reasons.append(f"Local model classified this as {label}")
        elif label in {"0", "1", "2"}:
            reasons.append(f"Local model predicted source label {label}; its meaning is not documented")
        if risk is None:
            action = "review" if reasons else "allow"
        else:
            threshold = self.metadata.get("quarantine_threshold")
            calibrated = self.metadata.get("quarantine_threshold_calibrated", False)
            action = "quarantine_candidate" if calibrated and threshold is not None and risk >= threshold else ("warn" if risk >= 0.5 else "allow")
        return {"label": label, "risk": risk, "confidence": confidence, "probabilities": dict(zip(classes, map(float, probabilities))) if probabilities is not None else None,
                "reasons": list(dict.fromkeys(reasons)), "action": action, "model_version": self.metadata.get("model_version", "local"),
                "latency_ms": (time.perf_counter() - started) * 1000}
