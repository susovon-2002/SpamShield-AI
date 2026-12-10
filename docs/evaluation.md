# Evaluation snapshot

**Run date:** 2026-12-09. All inference and training ran locally on CPU. The test partitions are group-aware holdouts from the supplied corpora, not an independent external real-world benchmark. Groups do not overlap between train, validation, and test. Metrics must not be read as production guarantees.

## Selected sparse models

| Task | Model | Test records | Accuracy | Macro-F1 | Default-decision FPR | Validated quarantine FPR / harmful recall | CPU latency / message | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SMS | Calibrated LinearSVC | 21,166 | 0.8122 | 0.8372 | 14.49% | 0.65% / 28.82% | 2.27 ms | 6.40 MB |
| Email | Calibrated LinearSVC | 4,618 | 0.9922 | 0.9922 | 1.02% | 0.41% / 98.39% | 6.18 ms | 3.15 MB |
| URL | Calibrated LinearSVC | 35,298 | 0.9972 | 0.9972 | 0.035% | 0.43% / 99.60% | 1.83 ms | 1.35 MB |

Quarantine thresholds were selected on validation data under a 0.5% legitimate false-positive constraint. The false-positive constraint is not guaranteed on new data. SMS has low harmful recall at that conservative threshold, so automatic SMS quarantine is not available in this application. URL results are for the UCI PhiUSIIL dataset distribution and raw URL text; they do not establish generalization to future or unseen phishing campaigns.

The PhiUSIIL target mapping follows the [UCI documentation](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset): 1 is legitimate and 0 is phishing. The dataset is licensed CC BY 4.0.

## Mobile model

The Android asset uses `SGDClassifier(loss=log_loss)` because its sparse TF-IDF model exports to a compact local format. Its held-out SMS score is 0.8100 accuracy and 0.8333 macro-F1. Exported Python predictions agreed with the desktop portable model on 200 test examples. The Kotlin model has not been run on a physical device; the parity figure does not replace device testing. The compressed mobile asset is 3.64 MB.

## Deep learning experiment

A compact TextCNN trained for three CPU epochs had 0.7613 test accuracy and 0.7860 macro-F1 on the same SMS holdout. It was not selected for deployment because the sparse baseline performed better. The state dictionary is 10.44 MB. No pretrained transformer was downloaded or fine-tuned.

## Dataset scope and limits

- Standardized unique rows: 141,607 SMS, 30,101 email, and 235,316 URLs (407,024 across the three separate task corpora).
- Low-memory sparse-model fitting used at most 50,000 training rows for SMS and URL and 21,054 for email. Train-only vectorizers were used.
- `phishing_messages.csv` and `phishing_campaigns.csv` have no label column and were not treated as labeled training data.
- A 630 MiB generic `df.csv` was inventoried (365,448 records) but excluded from training because `label,text` does not establish whether the messages are SMS or email in the local schema.
- The two `nlp_cleaned_data*.csv` files are Git LFS pointers without their data payloads.
- Source licensing, synthetic status, and language are unknown where the supplied files did not document them.

Raw metrics, confusion matrices, thresholds, and model cards are in `reports/model_metrics.json`, `reports/model_comparison.csv`, and `reports/evaluation/`.
## Android model bundle

The Android ML asset is an exported local SGD TF-IDF model. Its Kotlin probability calculation uses the same normalized one-vs-rest logistic probabilities as scikit-learn; on 200 held-out examples the exported probabilities differed by at most 5.96e-8, with 100% label agreement.

The already-trained SMS TextCNN was exported to ONNX and validated against its PyTorch checkpoint on 200 held-out examples: maximum absolute logit error 2.38e-6 and probability error 3.58e-7. On the full held-out SMS test split, TextCNN accuracy was 0.7613 and macro-F1 0.7860. The mobile ML model reached 0.8100 accuracy and 0.8333 macro-F1. Equal-weight averaging scored 0.8045 accuracy and 0.8231 macro-F1, so the ensemble was not selected.

The mobile model's validation-calibrated high-risk threshold is 0.9234 (validation false-positive rate 0.50%); on the held-out test split this threshold had 0.61% false-positive rate and 30.40% harmful recall. This threshold is not applied to hide/block texts unless the user-authorized Android inbox filtering integration supports it; the current non-default SMS receiver only classifies, alerts, and records.
