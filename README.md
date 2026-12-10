# MCIAI

Research codebase for multimodal salivary-gland lesion analysis using outpatient first-visit information and ultrasound data.

## Research task

The intended system has three outputs:

1. A structured, standardized ultrasound report.
2. A six-class tumor-subtype prediction.
3. An evidence-based explanation that links the prediction to the available clinical and imaging evidence.

The current working input specification is:
- Outpatient first-visit information, represented as natural-language text.
- Ultrasound image data (the exact source image/ROI selection rule will be fixed during the data audit).
- The corresponding tumor segmentation mask.

The six working subtype labels are:
- ACC — adenoid cystic carcinoma
- BCA — basal cell adenoma
- MEC — mucoepidermoid carcinoma
- PA — pleomorphic adenoma
- Other malignant
- Other benign

These labels and the report schema must be checked against the authoritative pathology and report tables before training.

## Data source

The dataset is stored separately in Google Drive. The repository must contain code and documentation only; do not commit patient-level images, masks, clinical records, pathology tables, exported datasets, checkpoints, or other sensitive data.

The current Drive folder contains separate areas for:
- Re-annotated image/mask data organized by case.
- Outpatient first-visit information.
- Ultrasound report text and structured report annotations.
- Pathology reference data.

See [docs/data_audit.md](docs/data_audit.md) for the initial audit checklist and [configs/base.yaml](configs/base.yaml) for the intended local data-path configuration.

## Repository layout

```text
.
├── configs/             # Experiment configuration
├── docs/                # Data contracts, audit notes, and methodology
├── scripts/             # Reproducible command-line entry points
├── src/mciai/           # Python package
└── tests/               # Unit and data-integrity tests
```

## Getting started

Use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
```

The model-specific dependencies and training commands will be added after confirming the target Qwen3-VL checkpoint, GPU environment, and image preprocessing contract.

## Initial development sequence

1. Audit the Drive data: file inventory, case-level joins, image/mask correspondence, label availability, missingness, and duplicate/patient grouping.
2. Freeze a versioned data manifest and patient-level train/validation/test split.
3. Implement and test preprocessing and the Qwen3-VL baseline.
4. Evaluate report generation, subtype classification, and evidence quality separately.
5. Add multimodal interaction and lesion-centric modules only after establishing a reproducible baseline.

## Data governance

- Keep the Drive dataset private and access-controlled.
- Use de-identified research identifiers in manifests and logs.
- Never commit raw or derived patient-level data to this repository.
- Do not place credentials, access tokens, or private Drive links in source files.
- Confirm institutional ethics and data-governance requirements before cloud-based model training or external processing.
