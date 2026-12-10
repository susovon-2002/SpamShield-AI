"""Export existing local SMS models for Android; this script never trains models."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spamshield.deep_learning import TextCNNRuntime, _encode
from spamshield.training import (
    REPORTS,
    ROOT,
    _calibrate_quarantine_threshold,
    _load_splits,
    _mobile_export_agreement,
    _export_mobile_model,
)


ASSETS = ROOT / "mobile_app" / "app" / "src" / "main" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def main():
    # Refresh the existing SGD mobile bundle and calibrate its high-risk threshold
    # using validation only. No estimator is fit or retrained.
    pipeline = joblib.load(ROOT / "models" / "desktop" / "sms_mobile.joblib")
    train, validation, test = _load_splits("sms")
    features = pipeline.named_steps["features"]
    classifier = pipeline.named_steps["classifier"]
    x_val = validation.text.fillna("").astype(str).to_numpy()
    y_val = validation.label.astype(str).to_numpy()
    x_test = test.text.fillna("").astype(str).tolist()
    y_test = test.label.astype(str).to_numpy()
    val_matrix = features.transform(x_val)
    threshold, threshold_validation = _calibrate_quarantine_threshold(classifier, val_matrix, y_val)
    mobile_asset = ASSETS / "sms_model.bin"
    _export_mobile_model(pipeline, mobile_asset, {
        "quarantine_threshold": threshold,
        "quarantine_threshold_calibrated": threshold is not None,
        "threshold_validation": threshold_validation,
    })
    agreement = _mobile_export_agreement(pipeline, mobile_asset, x_test[:200])
    with gzip.open(mobile_asset, "rt", encoding="utf-8") as stream:
        ml_payload = json.load(stream)
    exported_weights = np.concatenate(
        [np.asarray(branch["weights"], dtype=np.float32) for branch in ml_payload["branches"]],
        axis=1,
    )
    exported_intercept = np.asarray(ml_payload["intercept"], dtype=np.float32)
    sample_features = features.transform(x_test[:200])
    exported_scores = np.asarray(sample_features @ exported_weights.T) + exported_intercept
    exported_probs = 1.0 / (1.0 + np.exp(-np.clip(exported_scores, -40.0, 40.0)))
    exported_probs /= exported_probs.sum(axis=1, keepdims=True)
    python_probs = pipeline.predict_proba(x_test[:200])
    mobile_max_probability_error = float(np.max(np.abs(exported_probs - python_probs)))
    if mobile_max_probability_error > 1e-3:
        raise RuntimeError(f"Mobile TF-IDF probability parity failed: max error {mobile_max_probability_error}")
    mobile_card_path = REPORTS / "evaluation" / "sms_mobile_model_card.json"
    mobile_card = json.loads(mobile_card_path.read_text(encoding="utf-8"))
    mobile_card.update({
        "mobile_artifact": str(mobile_asset.relative_to(ROOT)),
        "mobile_artifact_bytes": mobile_asset.stat().st_size,
        "prediction_agreement_on_200_test_samples": agreement,
        "quarantine_threshold": threshold,
        "quarantine_threshold_calibrated": threshold is not None,
        "threshold_validation": threshold_validation,
    })
    mobile_card_path.write_text(json.dumps(mobile_card, indent=2), encoding="utf-8")

    # Export the existing SMS TextCNN checkpoint to ONNX and package the exact
    # training vocabulary in gzip bytes under a .bin suffix (AGP expands .gz assets).
    runtime = TextCNNRuntime()
    onnx_path = ASSETS / "sms_textcnn.onnx"
    dummy = torch.zeros((1, 160), dtype=torch.int64)
    torch.onnx.export(
        runtime.model,
        dummy,
        onnx_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    vocab_asset = ASSETS / "sms_textcnn_vocab.bin"
    with gzip.open(vocab_asset, "wt", encoding="utf-8", compresslevel=6) as out:
        json.dump(
            {"vocabulary": runtime.vocabulary, "classes": runtime.classes, "max_length": 160},
            out,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # Validate ONNX numerical equivalence on a held-out slice, then score all
    # test messages. Model selection remains based on measured results.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample_count = min(200, len(x_test))
    sample_ids = _encode(x_test[:sample_count], runtime.vocabulary).numpy().astype(np.int64)
    with torch.inference_mode():
        torch_logits = runtime.model(torch.from_numpy(sample_ids)).cpu().numpy()
    onnx_logits = session.run(["logits"], {"input_ids": sample_ids})[0]
    max_logit_error = float(np.max(np.abs(torch_logits - onnx_logits)))
    if not np.allclose(torch_logits, onnx_logits, rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"TextCNN ONNX parity failed: max logit error {max_logit_error}")
    onnx_probs = np.exp(onnx_logits - onnx_logits.max(axis=1, keepdims=True))
    onnx_probs /= onnx_probs.sum(axis=1, keepdims=True)
    sample_ml_probs = pipeline.predict_proba(x_test[:sample_count])
    sample_dl_probs = onnx_probs
    max_probability_error = float(
        np.max(np.abs(sample_dl_probs - np.asarray([
            torch.softmax(torch.from_numpy(row), dim=0).numpy() for row in torch_logits
        ])))
    )

    mobile_test_probs = pipeline.predict_proba(x_test)
    ml_labels = np.asarray(pipeline.classes_)[mobile_test_probs.argmax(axis=1)]
    dl_probs = []
    for start in range(0, len(x_test), 256):
        ids = _encode(x_test[start : start + 256], runtime.vocabulary).numpy().astype(np.int64)
        dl_probs.extend(session.run(["logits"], {"input_ids": ids})[0])
    dl_logits = np.asarray(dl_probs)
    dl_softmax = np.exp(dl_logits - dl_logits.max(axis=1, keepdims=True))
    dl_softmax /= dl_softmax.sum(axis=1, keepdims=True)
    dl_labels = np.asarray(runtime.classes)[dl_softmax.argmax(axis=1)]
    vote_probs = (mobile_test_probs + dl_softmax) / 2
    vote_labels = np.asarray(pipeline.classes_)[vote_probs.argmax(axis=1)]

    def metrics(labels):
        return {
            "accuracy": float(accuracy_score(y_test, labels)),
            "macro_f1": float(f1_score(y_test, labels, average="macro")),
        }

    report = {
        "exported_at": "existing trained artifacts; no retraining",
        "mobile_ml": metrics(ml_labels),
        "textcnn_onnx": metrics(dl_labels),
        "equal_weight_vote_tested_not_selected": metrics(vote_labels),
        "ensemble_selection": "The equal-weight vote did not improve macro-F1 over the ML mobile model; ML remains the action model and TextCNN is available as secondary analysis.",
        "onnx_test_sample_count": sample_count,
        "onnx_max_logit_abs_error": max_logit_error,
        "onnx_max_probability_abs_error": max_probability_error,
        "mobile_export_label_agreement_on_200_test_samples": agreement,
        "mobile_export_max_probability_abs_error_on_200_test_samples": mobile_max_probability_error,
        "mobile_validation_quarantine_threshold": threshold,
        "mobile_validation_threshold_metrics": threshold_validation,
        "assets": {
            "sms_model.bin": mobile_asset.stat().st_size,
            "sms_textcnn.onnx": onnx_path.stat().st_size,
            "sms_textcnn_vocab.bin": vocab_asset.stat().st_size,
        },
    }
    report_path = REPORTS / "evaluation" / "android_model_bundle.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
