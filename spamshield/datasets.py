"""Dataset discovery and defensive archive extraction."""
from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
REPORTS = ROOT / "reports"
FORMATS = {".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet", ".txt", ".eml"}
ARCHIVES = {".zip", ".tar", ".gz", ".7z"}
MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_ARCHIVE_FILES = 50_000
MAX_RATIO = 1000


def _archive_kind(path: Path) -> str | None:
    name = path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        return "tar"
    if name.endswith(".zip"):
        return "zip"
    if name.endswith(".tar"):
        return "tar"
    if name.endswith(".gz"):
        return "gzip"
    if name.endswith(".7z"):
        return "7z"
    return None


def _safe_target(root: Path, name: str) -> Path:
    # Interpret archive names as POSIX paths irrespective of host OS.
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or any(part in {"..", ""} for part in p.parts) or (p.parts and ":" in p.parts[0]):
        raise ValueError(f"unsafe archive path: {name!r}")
    target = (root / Path(*p.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"archive path escapes destination: {name!r}")
    return target


def _extract_zip(src: Path, dest: Path) -> list[Path]:
    created: list[Path] = []
    with zipfile.ZipFile(src) as zf:
        members = zf.infolist()
        if len(members) > MAX_ARCHIVE_FILES or sum(x.file_size for x in members) > MAX_ARCHIVE_BYTES:
            raise ValueError("archive exceeds extraction limits")
        for info in members:
            mode = (info.external_attr >> 16) & 0xFFFF
            if (mode & 0o170000) == 0o120000:
                raise ValueError(f"symbolic link rejected: {info.filename}")
            target = _safe_target(dest, info.filename)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if info.file_size and info.compress_size == 0 or (info.compress_size and info.file_size / info.compress_size > MAX_RATIO):
                raise ValueError(f"suspicious compression ratio: {info.filename}")
            if target.exists():
                raise FileExistsError(f"refusing to overwrite: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out, length=1024 * 1024)
            created.append(target)
    return created


def _extract_tar(src: Path, dest: Path) -> list[Path]:
    created: list[Path] = []
    with tarfile.open(src, "r:*") as tf:
        members = tf.getmembers()
        if len(members) > MAX_ARCHIVE_FILES or sum(max(0, m.size) for m in members) > MAX_ARCHIVE_BYTES:
            raise ValueError("archive exceeds extraction limits")
        for member in members:
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"link or special archive member rejected: {member.name}")
            target = _safe_target(dest, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                raise FileExistsError(f"refusing to overwrite: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tf.extractfile(member)
            if source is None:
                continue
            with source, target.open("xb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            created.append(target)
    return created


def extract_archive(src: Path, dest: Path) -> list[Path]:
    kind = _archive_kind(src)
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        return _extract_zip(src, dest)
    if kind == "tar":
        return _extract_tar(src, dest)
    if kind == "gzip":
        outname = src.name[:-3] if src.name.lower().endswith(".gz") else src.name + ".out"
        target = _safe_target(dest, outname)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            total = 0
            with gzip.open(src, "rb") as inp, target.open("xb") as out:
                while chunk := inp.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES:
                        raise ValueError("gzip exceeds extraction limit")
                    out.write(chunk)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return [target]
    if kind == "7z":
        raise RuntimeError("7z extraction is not enabled; install a vetted extractor and inspect members first")
    return []


def _read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv" or ext == ".tsv":
        csv.field_size_limit(10 * 1024 * 1024)
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                if ext == ".tsv":
                    sep = "\t"
                else:
                    with path.open("r", encoding=enc, errors="replace", newline="") as sample_file:
                        sample = sample_file.read(65536)
                    try:
                        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
                    except csv.Error:
                        sep = ","
                try:
                    return pd.read_csv(path, sep=sep, engine="c", encoding=enc, on_bad_lines="skip", nrows=1_000_000, low_memory=False)
                except (pd.errors.ParserError, ValueError):
                    return pd.read_csv(path, sep=sep, engine="python", encoding=enc, on_bad_lines="skip", nrows=1_000_000)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        return pd.DataFrame()
    if ext == ".xlsx":
        return pd.read_excel(path, nrows=1_000_000)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext in {".json", ".jsonl"}:
        try:
            return pd.read_json(path, lines=ext == ".jsonl")
        except ValueError:
            return pd.DataFrame()
    return pd.DataFrame()


def _inspect_large_csv(path: Path, item: dict) -> dict:
    """Stream large CSVs so inventorying does not require the whole file in RAM."""
    csv.field_size_limit(10 * 1024 * 1024)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    if sep != "\t":
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            sample = f.read(65536)
        try:
            sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            pass
    label_counts: dict[str, int] = {}
    lang_counts: dict[str, int] = {}
    missing: dict[str, int] = {}
    seen: set[int] = set()
    duplicates = 0
    total = 0
    dtypes = {}
    columns = []
    for chunk in pd.read_csv(path, sep=sep, engine="c", encoding="utf-8-sig", on_bad_lines="skip", chunksize=10000, low_memory=False):
        if not columns:
            columns = [str(c) for c in chunk.columns]
            dtypes = {str(c): str(t) for c, t in chunk.dtypes.items()}
            missing = {str(c): 0 for c in chunk.columns}
        total += len(chunk)
        for col, count in chunk.isna().sum().items():
            missing[str(col)] += int(count)
        if len(chunk.columns):
            for hv in pd.util.hash_pandas_object(chunk, index=False, categorize=True).to_numpy(dtype="uint64"):
                v = int(hv)
                if v in seen:
                    duplicates += 1
                else:
                    seen.add(v)
        for col in chunk.columns:
            key = str(col).strip().lower()
            if key in {"label", "class", "category", "type", "spam", "v1", "target", "is_spam"}:
                for k, v in chunk[col].astype(str).value_counts(dropna=False).items():
                    label_counts[str(k)] = label_counts.get(str(k), 0) + int(v)
                break
        for col in chunk.columns:
            if "lang" in str(col).lower():
                for k, v in chunk[col].astype(str).value_counts(dropna=False).items():
                    lang_counts[str(k)] = lang_counts.get(str(k), 0) + int(v)
                break
    item.update(record_count=total, column_names=columns, data_types=dtypes, missing_values=missing,
                duplicate_records=duplicates, classification_labels=label_counts, language_distribution=lang_counts)
    return item


def _inspect(path: Path, source_name: str) -> dict:
    item = {"dataset_name": path.stem, "original_file_path": source_name, "extracted_file_path": str(path),
            "file_format": path.suffix.lower().lstrip("."), "file_size_bytes": path.stat().st_size,
            "record_count": None, "column_names": [], "data_types": {}, "missing_values": {},
            "duplicate_records": None, "classification_labels": {}, "language_distribution": {},
            "source_and_license": None, "label_definition": None, "data_status": None, "inspection_error": None}
    if "phius" in path.name.lower():
        item["source_and_license"] = "UCI Machine Learning Repository dataset 967; CC BY 4.0; https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset"
        item["label_definition"] = "Label 1 = legitimate URL; label 0 = phishing URL (UCI documentation)"
    try:
        if path.suffix.lower() in {".csv", ".txt"} and path.stat().st_size < 1024:
            head = path.read_text(encoding="utf-8-sig", errors="replace")[:300]
            if "git-lfs.github.com/spec/v1" in head:
                item["data_status"] = "Git LFS pointer; dataset payload is not present"
                item["record_count"] = None
                item["inspection_error"] = "Git LFS pointer file, not a usable dataset"
                return item
        if path.suffix.lower() in {".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet"}:
            if path.suffix.lower() in {".csv", ".tsv"} and path.stat().st_size > 100 * 1024 * 1024:
                return _inspect_large_csv(path, item)
            df = _read_table(path)
            item.update(record_count=len(df), column_names=[str(c) for c in df.columns],
                        data_types={str(c): str(t) for c, t in df.dtypes.items()},
                        missing_values={str(c): int(n) for c, n in df.isna().sum().items()},
                        duplicate_records=int(df.duplicated().sum()) if len(df.columns) else 0)
            for col in df.columns:
                key = str(col).strip().lower()
                if key in {"label", "class", "category", "type", "spam", "v1", "target", "is_spam"}:
                    item["classification_labels"] = {str(k): int(v) for k, v in df[col].astype(str).value_counts(dropna=False).items()}
                    break
            for col in df.columns:
                if "lang" in str(col).lower():
                    item["language_distribution"] = {str(k): int(v) for k, v in df[col].astype(str).value_counts(dropna=False).head(100).items()}
                    break
        elif path.suffix.lower() in {".txt", ".eml"}:
            with path.open("r", encoding="utf-8-sig", errors="replace") as f:
                item["record_count"] = sum(1 for _ in f)
    except Exception as e:
        item["inspection_error"] = f"{type(e).__name__}: {e}"
    return item


def discover_sources(config_path: Path | None = None) -> list[Path]:
    found: set[Path] = set()
    for base in (DATA / "raw", DATA / "extracted"):
        if base.exists():
            for p in base.rglob("*"):
                if p.is_file() and (p.suffix.lower() in FORMATS or _archive_kind(p)):
                    found.add(p.resolve())
    if config_path is None:
        config_path = ROOT / "configs" / "datasets.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        for s in cfg.get("source_paths", []):
            p = Path(s).expanduser()
            if p.is_file():
                found.add(p.resolve())
    return sorted(found, key=lambda p: str(p).lower())


def build_inventory() -> list[dict]:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "raw").mkdir(exist_ok=True)
    extracted_root = DATA / "extracted"
    extracted_root.mkdir(exist_ok=True)
    sources = discover_sources()
    errors: list[dict] = []
    # Recursively discover archives contained within already extracted archives.
    queue = [p for p in sources if _archive_kind(p)]
    processed: set[Path] = set()
    while queue:
        src = queue.pop(0).resolve()
        if src in processed:
            continue
        processed.add(src)
        if len(processed) > MAX_ARCHIVE_FILES:
            errors.append({"source": str(src), "error": "nested archive count limit reached"})
            break
        if src.is_relative_to(extracted_root.resolve()):
            depth = len(src.relative_to(extracted_root.resolve()).parts)
            if depth > 10:
                errors.append({"source": str(src), "error": "nested archive depth limit reached"})
                continue
            name = src.name
            for suffix in (".tar.gz", ".zip", ".tar", ".tgz", ".gz", ".7z"):
                if name.lower().endswith(suffix):
                    name = name[:-len(suffix)]
                    break
            dest = src.parent / (name + ".contents")
        else:
            name = src.name
            for suffix in (".tar.gz", ".zip", ".tar", ".tgz", ".gz", ".7z"):
                if name.lower().endswith(suffix):
                    name = name[:-len(suffix)]
                    break
            dest = extracted_root / name
        try:
            if not dest.exists() or not any(dest.iterdir()):
                extract_archive(src, dest)
            queue.extend(p for p in dest.rglob("*") if p.is_file() and _archive_kind(p) and p.resolve() not in processed)
        except Exception as e:
            errors.append({"source": str(src), "error": f"{type(e).__name__}: {e}"})
    files: set[Path] = {p for p in sources if p.suffix.lower() in FORMATS}
    files.update(p.resolve() for p in extracted_root.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)
    # Workspace-provided raw and safely extracted tables are included; generated
    # processed tables and splits are outputs, not new source datasets.
    for base in (DATA / "raw", extracted_root):
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in FORMATS:
                files.add(p.resolve())
    records = [_inspect(p, str(p)) for p in sorted(files, key=lambda x: str(x).lower())]
    REPORTS.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(REPORTS / "dataset_inventory.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    (REPORTS / "dataset_analysis.json").write_text(json.dumps({"files": records, "extraction_errors": errors}, ensure_ascii=False, indent=2), encoding="utf-8")
    html = frame.to_html(index=False, escape=True) if not frame.empty else "<p>No supported data files were found.</p>"
    (REPORTS / "dataset_analysis.html").write_text("<!doctype html><meta charset='utf-8'><title>Dataset inventory</title><h1>Dataset inventory</h1>" + html + "<h2>Extraction errors</h2><pre>" + json.dumps(errors, indent=2) + "</pre>", encoding="utf-8")
    return records
