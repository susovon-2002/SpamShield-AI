# Architecture and data flow

```mermaid
flowchart LR
  A[User supplied CSV / ZIP] --> B[Safe inventory and extraction]
  B --> C[Schema inspection and normalization]
  C --> D[Deduplication and campaign grouping]
  D --> E[Group-aware train / validation / test splits]
  E --> F[TF-IDF word + character models]
  F --> G[Local model artifacts]
  G --> H[Windows IMAP TLS poller]
  G --> I[Android SMS receiver]
  H --> J[Local inference]
  I --> J
  J --> K[SQLite detection history]
  K --> L[Windows dashboard]
```

## Boundaries

- All message classification is local. The IMAP monitor makes a network connection only to the account's configured server over TLS.
- URLs are extracted and used as text, never visited. Attachments are skipped and never executed.
- Archive extraction rejects traversal, links, special files, extreme expansion, and overwrite attempts. Sources remain unchanged.
- Model training uses only observed labels. Source numeric labels remain numeric if their meaning is not established. The large `df.csv` file is inventoried but excluded from training in the low-memory workflow because its generic `label,text` schema does not distinguish SMS from email and its file size is 630 MiB.
- Exact duplicates are removed before splitting. Message templates are grouped after replacing URLs, phone numbers, and numeric tokens; train/validation/test groups are disjoint. The split is approximately 70/15/15 and group-aware, not class-stratified.
- The model is selected on validation macro-F1. Vectorizers are fit only on training rows. Test data is evaluated after model selection.
- Model confidence from softmax scores is not a guarantee of calibrated probability. Automatic quarantine is off by default. A quarantine threshold is recorded only when validation data has at least 100 explicit legitimate and 20 harmful samples and a threshold meets a 0.5% legitimate false-positive constraint.

## Current integrations

- **Windows:** Tk dashboard, local SQLite store, Windows DPAPI protected email credentials and message metadata, IMAP TLS unseen-message polling. Monitoring stops when the window exits. The current UI has no tray integration or Windows autostart. It does not move email to quarantine or restore it yet.
- **Android:** Kotlin `SMS_RECEIVED` receiver and local model loader. The app does not request the default SMS role. It classifies and notifies only; it does not block, quarantine, or restore SMS. A real device and permission grant are needed for integration testing.

## Dataset provenance

Dataset names, original paths, record counts, fields, types, missing values, duplicates, observed label counts, and language values are in `reports/dataset_inventory.csv` and `reports/dataset_analysis.json`. Unknown source/license and synthetic status are left unknown. See `reports/schema_detection.json` and `reports/preprocessing_summary.json` for processing decisions.
