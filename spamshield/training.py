"""CPU and memory bounded local baseline training and evaluation."""
from __future__ import annotations

import json
import gc
import gzip
import time
import warnings
from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
MODELS = ROOT / "models" / "desktop"
REPORTS = ROOT / "reports"


def _feature_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.99,
                                 max_features=60_000, strip_accents=None, sublinear_tf=True, dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                 max_features=40_000, sublinear_tf=True, dtype=np.float32)),
    ], n_jobs=1)


def _model_factories():
    return {
        "MultinomialNB": lambda: MultinomialNB(alpha=0.3),
        "ComplementNB": lambda: ComplementNB(alpha=0.3),
        "LogisticRegression": lambda: LogisticRegression(C=2.0, max_iter=300, class_weight="balanced", solver="lbfgs"),
        "LinearSVC": lambda: CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", max_iter=2000), cv=3, n_jobs=1),
        "SGD_log_loss": lambda: SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1000, tol=1e-3, class_weight="balanced", random_state=42),
    }


def _metrics(model, X, y) -> dict:
    pred = model.predict(X)
    labels = list(model.classes_)
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "labels": [str(x) for x in labels],
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    # Positive classes are only those explicitly marked as spam/phishing in source labels.
    positive = [x for x in labels if str(x).lower() in {"spam", "phishing"}]
    if positive:
        binary_y = np.isin(np.asarray(y, dtype=object), positive)
        binary_p = np.isin(np.asarray(pred, dtype=object), positive)
        tn = int(np.sum(~binary_y & ~binary_p)); fp = int(np.sum(~binary_y & binary_p))
        fn = int(np.sum(binary_y & ~binary_p)); tp = int(np.sum(binary_y & binary_p))
        result.update(false_positive_rate=fp / max(1, fp + tn), false_negative_rate=fn / max(1, fn + tp),
                      binary_confusion_matrix=[[tn, fp], [fn, tp]])
    if hasattr(model, "predict_proba") and len(labels) == 2:
        try:
            result["roc_auc"] = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
            result["pr_auc"] = float(average_precision_score(y, model.predict_proba(X)[:, 1], pos_label=labels[1]))
        except ValueError:
            pass
    return result


def _load_splits(kind: str):
    paths = [DATA / "splits" / f"{kind}_{s}.parquet" for s in ("train", "validation", "test")]
    if not all(p.exists() for p in paths):
        return None
    return tuple(pd.read_parquet(p) for p in paths)


def _export_mobile_model(pipeline: Pipeline, target: Path, metadata: dict | None = None) -> bool:
    """Export TF-IDF linear coefficients to a local gzip JSON model for the Kotlin runtime."""
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "calibrated_classifiers_"):
        classifier = classifier.calibrated_classifiers_[0].estimator
    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_, dtype=np.float32)
        intercept = np.asarray(getattr(classifier, "intercept_", np.zeros(weights.shape[0])), dtype=np.float32)
        classes = [str(x) for x in pipeline.classes_]
        if weights.shape[0] == 1 and len(classes) == 2:
            weights = np.vstack([np.zeros_like(weights[0]), weights[0]])
            intercept = np.array([0.0, float(intercept[0])], dtype=np.float32)
    elif hasattr(classifier, "feature_log_prob_"):
        weights = np.asarray(classifier.feature_log_prob_, dtype=np.float32)
        intercept = np.asarray(classifier.class_log_prior_, dtype=np.float32)
        classes = [str(x) for x in classifier.classes_]
    else:
        return False
    union = pipeline.named_steps["features"]
    payload = {"format": "spamshield-tfidf-linear-v1", "classes": classes,
               "intercept": intercept.tolist(), "branches": []}
    if metadata:
        payload.update(metadata)
    for name, vectorizer in union.transformer_list:
        vocab = vectorizer.vocabulary_
        idf = np.asarray(vectorizer.idf_, dtype=np.float32)
        offset = 0 if name == "word" else union.transformer_list[0][1].idf_.shape[0]
        branch_weights = weights[:, offset:offset + len(vocab)]
        payload["branches"].append({"kind": name, "vocab": {k: int(v) for k, v in vocab.items()}, "idf": idf.tolist(),
                                    "weights": branch_weights.tolist()})
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8", compresslevel=6) as out:
        json.dump(payload, out, ensure_ascii=False, separators=(",", ":"))
    return True


def _mobile_export_agreement(pipeline: Pipeline, asset: Path, samples: list[str]) -> float | None:
    """Compare exported sparse-linear scores with the desktop model on smoke samples."""
    if not asset.exists() or not samples:
        return None
    with gzip.open(asset, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    branches = payload["branches"]
    weights = np.concatenate([np.asarray(b["weights"], dtype=np.float32) for b in branches], axis=1)
    intercept = np.asarray(payload["intercept"], dtype=np.float32)
    matrix = pipeline.named_steps["features"].transform(samples)
    exported = np.asarray(matrix @ weights.T) + intercept
    guess = np.asarray(payload["classes"], dtype=object)[np.argmax(exported, axis=1)]
    actual = pipeline.predict(samples)
    return float(np.mean(guess.astype(str) == actual.astype(str)))


def _calibrate_quarantine_threshold(model, X_val, y_val) -> tuple[float | None, dict]:
    """Choose a threshold from validation data with a strict legitimate FPR bound."""
    if not hasattr(model, "predict_proba"):
        return None, {"calibrated": False, "reason": "model has no probability output"}
    classes = [str(x).lower() for x in model.classes_]
    positive_idx = [i for i, label in enumerate(classes) if label in {"spam", "phishing"}]
    negative = np.isin(np.asarray(y_val, dtype=str), ["legitimate"])
    positive = np.isin(np.asarray(y_val, dtype=str), ["spam", "phishing"])
    if not positive_idx or int(negative.sum()) < 100 or int(positive.sum()) < 20:
        return None, {"calibrated": False, "reason": "validation set lacks enough explicitly labeled legitimate and harmful examples",
                      "validation_legitimate": int(negative.sum()), "validation_harmful": int(positive.sum())}
    risk = model.predict_proba(X_val)[:, positive_idx].sum(axis=1)
    best = None
    for threshold in np.unique(risk)[::-1]:
        pred = risk >= threshold
        fpr = float(np.sum(pred & negative) / max(1, int(negative.sum())))
        recall = float(np.sum(pred & positive) / max(1, int(positive.sum())))
        if fpr <= 0.005 and (best is None or recall > best["harmful_recall"] or (recall == best["harmful_recall"] and threshold > best["threshold"])):
            best = {"threshold": float(threshold), "false_positive_rate": fpr, "harmful_recall": recall}
    return (best["threshold"], {"calibrated": True, **best, "fpr_constraint": 0.005}) if best else (None, {"calibrated": False, "reason": "no validation threshold met the 0.5% false-positive constraint"})


def _train_text_kind(kind: str, profile: str = "low-memory") -> list[dict]:
    splits = _load_splits(kind)
    if splits is None:
        return [{"dataset": kind, "status": "skipped: no valid group-aware labeled split"}]
    train, val, test = splits
    text_col = "url" if kind == "url" else ("subject" if kind == "email" and "subject" in train else "text")
    if kind == "email" and "body" in train:
        train = train.copy(); val = val.copy(); test = test.copy()
        for frame in (train, val, test):
            frame["_text"] = (frame.get("subject", "").fillna("").astype(str) + " " + frame["body"].fillna("").astype(str)).str.strip()
        text_col = "_text"
    if profile == "low-memory" and len(train) > 50_000:
        # Reproducible cap, sampled after group splitting. Testing remains untouched.
        train = train.sample(n=50_000, random_state=42)
    X_train = train[text_col].fillna("").astype(str).to_numpy()
    y_train = train["label"].astype(str).to_numpy()
    X_val = val[text_col].fillna("").astype(str).to_numpy()
    y_val = val["label"].astype(str).to_numpy()
    X_test = test[text_col].fillna("").astype(str).to_numpy()
    y_test = test["label"].astype(str).to_numpy()
    if len(set(y_train)) < 2 or len(set(y_val)) < 2 or len(set(y_test)) < 2:
        return [{"dataset": kind, "status": "skipped: a split does not contain at least two observed classes"}]
    results = []
    factories = _model_factories()
    features = _feature_union()
    try:
        X_train_features = features.fit_transform(X_train)
        X_val_features = features.transform(X_val)
        X_test_features = features.transform(X_test)
    except Exception as exc:
        return [{"dataset": kind, "status": "feature extraction failed", "error": f"{type(exc).__name__}: {exc}"}]
    fitted = {}
    for name, factory in factories.items():
        started = time.perf_counter()
        model = factory()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train_features, y_train)
            val_m = _metrics(model, X_val_features, y_val)
            elapsed = time.perf_counter() - started
            results.append({"dataset": kind, "model": name, "status": "trained", "train_count": len(train),
                            "validation_count": len(val), "test_count": len(test), "fit_seconds": elapsed,
                            "validation": val_m})
            fitted[name] = model
            del model
            gc.collect()
        except Exception as exc:
            results.append({"dataset": kind, "model": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    successful = [r for r in results if r["status"] == "trained"]
    if not successful:
        return results
    # Model selection uses validation only. The test set is untouched until selection is fixed.
    best = max(successful, key=lambda r: (r["validation"]["macro_f1"], r["validation"]["balanced_accuracy"]))
    chosen = best["model"]
    # Fit text features only on training data; the validation split is used for
    # threshold calibration and test remains untouched until all choices are fixed.
    selected = fitted[chosen]
    final = Pipeline([("features", features), ("classifier", selected)])
    threshold, threshold_meta = _calibrate_quarantine_threshold(selected, X_val_features, y_val)
    test_m = _metrics(selected, X_test_features, y_test)
    if threshold is not None:
        classes = [str(x).lower() for x in selected.classes_]
        positive_idx = [i for i, label in enumerate(classes) if label in {"spam", "phishing"}]
        if positive_idx:
            risk = selected.predict_proba(X_test_features)[:, positive_idx].sum(axis=1)
            actual = np.isin(y_test, ["spam", "phishing"])
            candidate = risk >= threshold
            test_m["validated_quarantine_threshold"] = float(threshold)
            test_m["quarantine_candidate_count"] = int(candidate.sum())
            test_m["quarantine_false_positive_rate"] = float(np.sum(candidate & ~actual) / max(1, np.sum(~actual)))
            test_m["quarantine_harmful_recall"] = float(np.sum(candidate & actual) / max(1, np.sum(actual)))
            test_m["quarantine_precision"] = float(np.sum(candidate & actual) / max(1, np.sum(candidate)))
    # Include feature transformation and classifier costs in local inference latency.
    final.predict(X_test[:min(10, len(X_test))])
    start_predict = time.perf_counter()
    latency_sample = X_test[:min(200, len(X_test))]
    for text in latency_sample:
        final.predict([text])
    test_m["mean_inference_ms_per_message"] = (time.perf_counter() - start_predict) * 1000 / max(1, len(latency_sample))
    REPORTS.joinpath("evaluation").mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    artifact = MODELS / f"{kind}_text.joblib"
    joblib.dump(final, artifact, compress=3)
    mobile_artifact = None
    mobile_artifact_bytes = None
    mobile_export_agreement = None
    if kind == "sms":
        # Keep gzip bytes under a non-.gz extension. Android Gradle's asset
        # packaging inflates precompressed .gz files and strips the suffix,
        # so AssetManager.open("*.gz") then fails at runtime.
        mobile_path = ROOT / "mobile_app" / "app" / "src" / "main" / "assets" / "sms_model.bin"
        mobile_card_path = REPORTS / "evaluation" / "sms_mobile_model_card.json"
        if mobile_card_path.exists():
            mobile_card = json.loads(mobile_card_path.read_text(encoding="utf-8"))
            mobile_artifact = mobile_card.get("mobile_artifact")
            mobile_artifact_bytes = mobile_card.get("mobile_artifact_bytes")
            mobile_export_agreement = mobile_card.get("prediction_agreement_on_test_samples")
        elif _export_mobile_model(final, mobile_path):
            mobile_artifact = str(mobile_path.relative_to(ROOT))
            mobile_artifact_bytes = mobile_path.stat().st_size
            mobile_export_agreement = _mobile_export_agreement(final, mobile_path, list(X_test[:200]))
    metadata = {"model_version": "0.1.0", "dataset": kind, "selected_model": chosen,
                "selection_metric": "validation macro_f1", "validation": best["validation"], "test": test_m,
                "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "training_records": len(train), "validation_records": len(val), "test_records": len(test),
                "observed_labels": [str(x) for x in sorted(set(y_train))], "artifact": str(artifact.relative_to(ROOT)),
                "artifact_bytes": artifact.stat().st_size,
                "mobile_artifact": mobile_artifact,
                "mobile_artifact_bytes": mobile_artifact_bytes,
                "mobile_prediction_agreement_on_200_test_samples": mobile_export_agreement,
                "provenance": sorted(set(train["source_dataset"].astype(str))) if "source_dataset" in train else [],
                "quarantine_threshold": threshold, "quarantine_threshold_calibrated": threshold is not None,
                "threshold_validation": threshold_meta}
    (REPORTS / "evaluation" / f"{kind}_model_card.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in successful:
        r["test"] = test_m if r["model"] == chosen else None
        r["selected"] = r["model"] == chosen
    return results


def write_reports(results: list[dict]):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "model_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.json_normalize(results).to_csv(REPORTS / "model_comparison.csv", index=False)
    rows = [r for r in results if r.get("selected")]
    md = ["# Best model summary", "", "Model selection used validation macro-F1. Held-out test data was used only after model selection.", ""]
    if not rows:
        md += ["No model was selected. See `model_metrics.json` for skip/failure reasons."]
    else:
        for r in rows:
            md.append(f"- **{r['dataset']}**: {r['model']}; test macro-F1={r['test']['macro_f1']:.4f}, accuracy={r['test']['accuracy']:.4f}; model file under `models/desktop/`.")
    (REPORTS / "best_model_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    table = pd.json_normalize(results).to_html(index=False, escape=True) if results else "<p>No results.</p>"
    (REPORTS / "evaluation_report.html").write_text("<!doctype html><meta charset='utf-8'><title>Model evaluation</title><h1>Measured model results</h1>" + table, encoding="utf-8")


def train_mobile_sgd(profile: str = "low-memory") -> dict:
    """Fit a portable softmax linear SMS model using the desktop train-only vocabulary."""
    splits = _load_splits("sms")
    if splits is None:
        raise RuntimeError("SMS train/validation/test splits are unavailable")
    train_df, val_df, test_df = splits
    if profile == "low-memory" and len(train_df) > 50_000:
        train_df = train_df.sample(n=50_000, random_state=42)
    text_col = "text"
    x_train = train_df[text_col].fillna("").astype(str).to_numpy()
    y_train = train_df.label.astype(str).to_numpy()
    x_val = val_df[text_col].fillna("").astype(str).to_numpy()
    y_val = val_df.label.astype(str).to_numpy()
    x_test = test_df[text_col].fillna("").astype(str).to_numpy()
    y_test = test_df.label.astype(str).to_numpy()
    desktop_path = MODELS / "sms_text.joblib"
    desktop = joblib.load(desktop_path)
    features = desktop.named_steps["features"]
    train_x = features.transform(x_train)
    val_x = features.transform(x_val)
    test_x = features.transform(x_test)
    portable = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1000, tol=1e-3,
                             class_weight="balanced", random_state=42)
    portable.fit(train_x, y_train)
    val_metrics = _metrics(portable, val_x, y_val)
    test_metrics = _metrics(portable, test_x, y_test)
    test_metrics["mean_inference_ms_per_message"] = None  # filled with end-to-end measurement below
    pipeline = Pipeline([("features", features), ("classifier", portable)])
    samples = x_test[:min(200, len(x_test))]
    start = time.perf_counter()
    for sample in samples:
        pipeline.predict([sample])
    test_metrics["mean_inference_ms_per_message"] = (time.perf_counter() - start) * 1000 / max(1, len(samples))
    MODELS.mkdir(parents=True, exist_ok=True)
    artifact = MODELS / "sms_mobile.joblib"
    joblib.dump(pipeline, artifact, compress=3)
    # Android Gradle treats .gz assets specially (inflates and renames them).
    # Keep gzip content under .bin so AssetManager sees this exact filename.
    mobile_asset = ROOT / "mobile_app" / "app" / "src" / "main" / "assets" / "sms_model.bin"
    quarantine_threshold, threshold_validation = _calibrate_quarantine_threshold(portable, val_x, y_val)
    _export_mobile_model(pipeline, mobile_asset, {
        "quarantine_threshold": quarantine_threshold,
        "quarantine_threshold_calibrated": quarantine_threshold is not None,
        "threshold_validation": threshold_validation,
    })
    agreement = _mobile_export_agreement(pipeline, mobile_asset, list(samples))
    card = {"model_version": "0.1.0", "dataset": "sms", "platform": "android",
            "selected_model": "SGDClassifier(log_loss)", "selection_reason": "softmax linear model exports to a small, dependency-free local format with directly comparable predictions",
            "validation": val_metrics, "test": test_metrics, "training_records": len(train_df),
            "validation_records": len(val_df), "test_records": len(test_df), "observed_labels": sorted(set(y_train)),
            "desktop_vocabulary_source": str(desktop_path.relative_to(ROOT)),
            "artifact": str(artifact.relative_to(ROOT)), "artifact_bytes": artifact.stat().st_size,
            "mobile_artifact": str(mobile_asset.relative_to(ROOT)), "mobile_artifact_bytes": mobile_asset.stat().st_size,
            "prediction_agreement_on_test_samples": agreement,
            "quarantine_threshold": quarantine_threshold,
            "quarantine_threshold_calibrated": quarantine_threshold is not None,
            "threshold_validation": threshold_validation,
            "provenance": sorted(set(train_df.source_dataset.astype(str)))}
    (REPORTS / "evaluation" / "sms_mobile_model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return card


def refresh_deployment_metrics() -> list[dict]:
    """Measure serialized end-to-end local latency and fixed validation-threshold results."""
    results_path = REPORTS / "model_metrics.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    for kind in ("sms", "email", "url"):
        selected_rows = [r for r in results if r.get("dataset") == kind and r.get("selected")]
        card_path = REPORTS / "evaluation" / f"{kind}_model_card.json"
        model_path = MODELS / f"{kind}_text.joblib"
        splits = _load_splits(kind)
        if not selected_rows or not card_path.exists() or not model_path.exists() or splits is None:
            continue
        _, _, test = splits
        text_col = "url" if kind == "url" else ("text" if kind == "sms" else "body")
        x = test[text_col].fillna("").astype(str)
        if kind == "email" and "subject" in test:
            x = (test["subject"].fillna("").astype(str) + " " + x).str.strip()
        y = test.label.astype(str).to_numpy()
        model = joblib.load(model_path)
        sample = x.iloc[:min(200, len(x))].tolist()
        for text in sample[:5]:
            model.predict([text])
        started = time.perf_counter()
        for text in sample:
            model.predict([text])
        latency = (time.perf_counter() - started) * 1000 / max(1, len(sample))
        row = selected_rows[0]
        test_metrics = row.get("test") or {}
        test_metrics["mean_inference_ms_per_message"] = latency
        card = json.loads(card_path.read_text(encoding="utf-8"))
        threshold = card.get("quarantine_threshold") if card.get("quarantine_threshold_calibrated") else None
        if threshold is not None and hasattr(model, "predict_proba"):
            probs = model.predict_proba(x.tolist())
            classes = [str(c).lower() for c in model.classes_]
            harmful_idx = [i for i, label in enumerate(classes) if label in {"spam", "phishing"}]
            if harmful_idx:
                risk = probs[:, harmful_idx].sum(axis=1)
                actual = np.isin(y, ["spam", "phishing"])
                candidate = risk >= threshold
                test_metrics.update({"validated_quarantine_threshold": float(threshold),
                                     "quarantine_candidate_count": int(candidate.sum()),
                                     "quarantine_false_positive_rate": float(np.sum(candidate & ~actual) / max(1, np.sum(~actual))),
                                     "quarantine_harmful_recall": float(np.sum(candidate & actual) / max(1, np.sum(actual))),
                                     "quarantine_precision": float(np.sum(candidate & actual) / max(1, np.sum(candidate)))})
        card["test"] = test_metrics
        card["artifact_bytes"] = model_path.stat().st_size
        card["measured_end_to_end_inference_ms_per_message"] = latency
        card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
        row["test"] = test_metrics
    write_reports(results)
    return results


def train(profile: str = "low-memory") -> list[dict]:
    results = []
    for kind in ("sms", "email", "url"):
        results.extend(_train_text_kind(kind, profile))
    write_reports(results)
    return results
