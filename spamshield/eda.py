"""Create compact dataset EDA charts and a summary report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import __version__
from .preprocess import prepare

ROOT = Path(__file__).resolve().parents[1]


def generate() -> dict:
    processed = ROOT / "datasets" / "processed"
    expected = {k: processed / f"master_{k}_dataset.parquet" for k in ("sms", "email", "url")}
    datasets = {k: pd.read_parquet(p) for k, p in expected.items() if p.exists()}
    if len(datasets) != len(expected):
        datasets = prepare()
    out = ROOT / "reports" / "eda"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"spamshield_version": __version__, "datasets": {}}
    figures = []
    for kind, df in datasets.items():
        item = {"records": int(len(df)), "columns": list(map(str, df.columns))}
        if "label" in df:
            labels = df["label"].fillna("unlabeled").astype(str).value_counts()
            item["label_distribution"] = labels.to_dict()
            if not labels.empty:
                fig, ax = plt.subplots(figsize=(8, 4))
                labels.plot(kind="bar", ax=ax, color="#3f83f8")
                ax.set(title=f"{kind.upper()} class distribution", ylabel="Records", xlabel="Observed source label")
                fig.tight_layout()
                target = out / f"{kind}_class_distribution.png"
                fig.savefig(target, dpi=140)
                plt.close(fig)
                figures.append(target.name)
        text_col = "url" if kind == "url" else ("body" if kind == "email" else "text")
        if text_col in df:
            lengths = df[text_col].fillna("").astype(str).str.len()
            item["length_chars"] = {"median": float(lengths.median()) if len(lengths) else 0,
                                     "mean": float(lengths.mean()) if len(lengths) else 0,
                                     "p95": float(lengths.quantile(.95)) if len(lengths) else 0,
                                     "max": int(lengths.max()) if len(lengths) else 0}
            if not lengths.empty:
                fig, ax = plt.subplots(figsize=(8, 4))
                lengths.clip(upper=lengths.quantile(.99)).plot(kind="hist", bins=40, ax=ax, color="#13b8a6")
                ax.set(title=f"{kind.upper()} length distribution (clipped at p99)", xlabel="Characters", ylabel="Records")
                fig.tight_layout()
                target = out / f"{kind}_length_distribution.png"
                fig.savefig(target, dpi=140)
                plt.close(fig)
                figures.append(target.name)
        if "language" in df:
            item["language_distribution"] = df["language"].fillna("und").value_counts().head(100).to_dict()
        if "source_dataset" in df:
            item["source_distribution"] = df["source_dataset"].value_counts().to_dict()
        summary["datasets"][kind] = item
    summary["figures"] = figures
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=int), encoding="utf-8")
    sections = ["<!doctype html><meta charset='utf-8'><title>SpamShield EDA</title><h1>Exploratory data analysis</h1>"]
    for kind, item in summary["datasets"].items():
        sections.append(f"<h2>{kind.title()}</h2><pre>{json.dumps(item, ensure_ascii=False, indent=2, default=int)}</pre>")
    sections += [f"<figure><img style='max-width:100%' src='{name}'><figcaption>{name}</figcaption></figure>" for name in figures]
    (out / "index.html").write_text("\n".join(sections), encoding="utf-8")
    return summary
