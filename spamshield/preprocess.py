"""Schema-guided normalization for SMS, email, and URL datasets."""
from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from email import policy
from email.parser import BytesParser
from pathlib import Path

import pandas as pd

from .datasets import DATA, REPORTS, _read_table, build_inventory

TEXT_NAMES = {"text", "message", "sms", "content", "body", "message_body", "email_text", "v2", "mail_body"}
SUBJECT_NAMES = {"subject", "email_subject"}
SENDER_NAMES = {"sender", "from", "from_email", "email", "phone", "number", "address", "sender_id"}
LABEL_NAMES = ("label", "class", "category", "type", "spam", "target", "is_spam", "v1", "status", "result")
URL_NAMES = {"url", "link", "website", "domain", "phishing_url"}
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d .()\-]{6,}\d)(?!\w)")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
TAG_RE = re.compile(r"<[^>]{1,200}>")


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = unicodedata.normalize("NFKC", html.unescape(str(value)))
    s = TAG_RE.sub(" ", s)
    s = re.sub(r"[\r\n\t]+", " ", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def norm_label(value: object, dataset_name: str = "") -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = clean_text(value).lower().replace("_", " ").replace("-", " ").strip()
    if "phius" in dataset_name.lower() or "phius" in Path(dataset_name).name.lower():
        if s == "1":
            return "legitimate"
        if s == "0":
            return "phishing"
    if s in {"0", "1", "2"}:
        return s
    if s in {"ham", "legitimate", "legit", "benign", "safe", "normal", "not spam", "not phishing", "clean", "0"}:
        # Numeric zero is only safely interpreted for well-known binary SMS datasets.
        if s == "0" and "spam" not in dataset_name.lower() and "ham" not in dataset_name.lower():
            return "0"
        return "legitimate"
    if s in {"spam", "junk", "unsolicited", "1"}:
        if s == "1" and not any(k in dataset_name.lower() for k in ("spam", "smish", "phish")):
            return "1"
        return "spam"
    if any(k in s for k in ("phish", "smish", "scam", "fraud", "malicious")):
        return "phishing"
    if s in {"2"}:
        return "2"
    return s if s else None


def _columns(df: pd.DataFrame) -> dict:
    names = {str(c).strip().lower(): c for c in df.columns}
    label = next((names[n] for n in LABEL_NAMES if n in names), None)
    url = next((names[n] for n in URL_NAMES if n in names), None)
    subject = next((names[n] for n in SUBJECT_NAMES if n in names), None)
    sender = next((names[n] for n in SENDER_NAMES if n in names), None)
    # Prefer a semantically named text field; fall back only when a table has a clear label.
    text = next((names[n] for n in TEXT_NAMES if n in names and names[n] != label), None)
    body = next((names[n] for n in ("body", "email_body", "message_body") if n in names), None)
    if text is None and subject is not None:
        text = body
    return {"label": label, "url": url, "subject": subject, "sender": sender, "text": text}


def _language(row: pd.Series, df: pd.DataFrame) -> str:
    for col in df.columns:
        if "lang" in str(col).lower() and pd.notna(row[col]):
            return clean_text(row[col])
    return "und"


def _is_url_table(df: pd.DataFrame, cols: dict) -> bool:
    if cols["url"] is not None and cols["text"] is None:
        return True
    # URL feature tables may call the domain column hostname or have URL-like column names.
    return any(str(c).lower() in {"url", "domain", "hostname", "phishing url"} for c in df.columns)


def _source_type(path: Path, df: pd.DataFrame, cols: dict) -> str | None:
    if cols["text"] is not None and cols["label"] is not None:
        if cols["subject"] is not None or any(t in path.name.lower() for t in ("email", "enron", "mail")):
            return "email"
        if any(t in path.name.lower() for t in ("sms", "spam", "scam", "smish", "dataset_10191")):
            return "sms"
        if {str(c).lower() for c in df.columns}.issuperset({"label", "text", "url", "email", "phone"}):
            return "sms"
        return None
    if cols["subject"] is not None:
        return "email"
    if _is_url_table(df, cols):
        return "url"
    # No guessing where schema evidence is insufficient.
    return None


def _source_paths() -> list[Path]:
    paths = []
    for base in (DATA / "extracted", DATA / "raw"):
        if base.exists():
            paths += [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet"}]
    # Add external direct files explicitly named in the config.
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "datasets.json").read_text(encoding="utf-8"))
    paths += [Path(x) for x in cfg.get("source_paths", []) if Path(x).is_file() and Path(x).suffix.lower() in {".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet"}]
    return sorted(set(p.resolve() for p in paths))


def _group_key(text: str) -> str:
    s = text.lower()
    s = URL_RE.sub(" URL ", s)
    s = PHONE_RE.sub(" PHONE ", s)
    s = EMAIL_RE.sub(" EMAIL ", s)
    s = re.sub(r"\b\d+\b", " NUM ", s)
    s = re.sub(r"[^\w\s$€£₹%]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:20]


def prepare() -> dict[str, pd.DataFrame]:
    if not (REPORTS / "dataset_inventory.csv").exists():
        build_inventory()
    datasets: dict[str, list[pd.DataFrame]] = {"sms": [], "email": [], "url": []}
    schema_rows = []
    for path in _source_paths():
        if path.stat().st_size > 100 * 1024 * 1024:
            schema_rows.append({"path": str(path), "status": "skipped: source exceeds 100 MiB in low-memory profile", "size_bytes": path.stat().st_size})
            continue
        try:
            df = _read_table(path)
        except Exception as exc:
            schema_rows.append({"path": str(path), "status": f"read error: {type(exc).__name__}: {exc}"})
            continue
        if df.empty:
            schema_rows.append({"path": str(path), "status": "empty or unreadable table", "columns": list(map(str, df.columns))})
            continue
        cols = _columns(df)
        kind = _source_type(path, df, cols)
        schema_rows.append({"path": str(path), "status": "recognized" if kind else "unrecognized schema", "type": kind, "columns": list(map(str, df.columns)), "selected_columns": {k: str(v) if v is not None else None for k, v in cols.items()}})
        if kind is None:
            continue
        raw_labels = df[cols["label"]] if cols["label"] is not None else pd.Series([None] * len(df), index=df.index, dtype=object)
        labels = raw_labels.map(lambda v: norm_label(v, path.name))
        if kind != "url" and cols["text"] is None and cols["subject"] is None:
            continue
        if kind == "url":
            url_col = cols["url"] or next((c for c in df.columns if str(c).lower() in {"url", "domain", "hostname", "phishing url"}), None)
            if url_col is None:
                continue
            text = df[url_col].fillna("").astype(str).map(clean_text)
            frame = pd.DataFrame({"url": text, "label": labels, "source_dataset": path.name,
                                  "_original_label": raw_labels.fillna("").astype(str)}, index=df.index)
            frame = frame[frame.url.ne("")]
            frame["group_id"] = frame.url.str.lower().str.strip().map(lambda v: hashlib.sha256(v.encode("utf-8")).hexdigest()[:20])
            datasets[kind].append(frame)
            continue
        subject = df[cols["subject"]].fillna("").astype(str).map(clean_text) if cols["subject"] is not None else pd.Series("", index=df.index)
        body_col = cols["text"] or cols["subject"]
        body = df[body_col].fillna("").astype(str).map(clean_text)
        text = df[cols["text"]].fillna("").astype(str).map(clean_text) if cols["text"] is not None else pd.Series("", index=df.index)
        merged = (subject + " " + body).str.strip()
        sender = df[cols["sender"]].fillna("").astype(str).map(clean_text) if cols["sender"] is not None else pd.Series("", index=df.index)
        lang_col = next((c for c in df.columns if "lang" in str(c).lower()), None)
        language = df[lang_col].fillna("und").astype(str) if lang_col is not None else pd.Series("und", index=df.index)
        frame = pd.DataFrame({"label": labels, "language": language, "sender": sender,
                              "source_dataset": path.name, "contains_url": merged.str.contains(URL_RE, na=False),
                              "contains_phone": merged.str.contains(PHONE_RE, na=False),
                              "contains_email": merged.str.contains(EMAIL_RE, na=False),
                              "is_synthetic": None, "group_id": merged.map(_group_key),
                              "_original_label": raw_labels.fillna("").astype(str)}, index=df.index)
        if kind == "email":
            frame.insert(0, "subject", subject)
            frame.insert(1, "body", body)
            frame["url_count"] = merged.map(lambda v: len(URL_RE.findall(v)))
            frame["attachment_count"] = 0
        else:
            frame.insert(0, "text", text.where(text.ne(""), body))
        frame = frame[merged.ne("")]
        datasets[kind].append(frame)

    outputs = {}
    for kind, frames in datasets.items():
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not df.empty:
            text_col = "url" if kind == "url" else ("body" if kind == "email" else "text")
            df["_norm"] = df[text_col].map(lambda v: re.sub(r"\s+", " ", clean_text(v)).lower())
            # Record ambiguous labels before deduplication; retain distinct label conflicts out of training.
            conflicts = df.groupby("_norm")["label"].nunique(dropna=True)
            conflict_keys = set(conflicts[conflicts > 1].index)
            df["_conflicting_label"] = df["_norm"].isin(conflict_keys)
            df = df.drop_duplicates("_norm", keep="first").reset_index(drop=True)
            df["message_id" if kind == "sms" else ("email_id" if kind == "email" else "url_id")] = [hashlib.sha256((kind + x).encode()).hexdigest()[:24] for x in df["_norm"]]
            df = df.drop(columns=["_norm"])
        outputs[kind] = df
        outdir = DATA / "processed"
        outdir.mkdir(parents=True, exist_ok=True)
        stem = f"master_{kind}_dataset"
        df.to_csv(outdir / f"{stem}.csv", index=False)
        try:
            df.to_parquet(outdir / f"{stem}.parquet", index=False)
        except Exception:
            pass
    (REPORTS / "schema_detection.json").write_text(json.dumps(schema_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    # Leakage-aware grouped split, only for labeled, non-conflicting records.
    splits = DATA / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    for kind, df in outputs.items():
        if df.empty or "label" not in df:
            continue
        usable = df[df["label"].notna() & ~df["_conflicting_label"]].copy() if "_conflicting_label" in df else df[df["label"].notna()].copy()
        if len(usable) < 10 or usable["label"].nunique() < 2:
            continue
        from sklearn.model_selection import GroupShuffleSplit
        groups = usable["group_id"] if "group_id" in usable else usable.index.astype(str)
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        trainval_idx, test_idx = next(splitter.split(usable, usable["label"], groups))
        trainval = usable.iloc[trainval_idx]
        train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=43).split(trainval, trainval["label"], trainval["group_id"]))
        for split, frame in (("train", trainval.iloc[train_idx]), ("validation", trainval.iloc[val_idx]), ("test", usable.iloc[test_idx])):
            frame.to_parquet(splits / f"{kind}_{split}.parquet", index=False)
    summary = {k: {"records": len(v), "labeled_records": int(v["label"].notna().sum()) if "label" in v else 0,
                   "label_distribution": v["label"].value_counts(dropna=False).to_dict() if "label" in v else {},
                   "sources": v["source_dataset"].value_counts().to_dict() if "source_dataset" in v else {}} for k, v in outputs.items()}
    (REPORTS / "preprocessing_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=int), encoding="utf-8")
    return outputs
