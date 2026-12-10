# Data audit

## Drive inventory observed

The shared Drive folder is accessible. Its top-level contents include:
- A case-organized image/annotation directory.
- An outpatient first-visit information directory with an Excel table and a JSON export.
- An ultrasound-report directory with an Excel table and a JSON export.
- A pathology reference workbook.

A sample case directory contains an NRRD image, an NRRD segmentation file, and a PNG image. This is an inventory observation only; the exact role of each asset in the model input must be confirmed before preprocessing is implemented.

## Required checks before training

- [ ] Enumerate all files and record file types, sizes, and checksums where available.
- [ ] Establish the authoritative case identifier and join rules across all tables and image folders.
- [ ] Confirm whether multiple folder suffixes or acquisitions belong to one patient; keep all records from one patient in the same split.
- [ ] Confirm which image file is the intended ultrasound input (ROI, full frame, or another derived image).
- [ ] Confirm the spatial relationship and coordinate conventions between each image and its segmentation.
- [ ] Validate image/mask dimensions, orientation, spacing, and non-empty mask coverage.
- [ ] Confirm the authoritative pathology subtype labels and map them to the six working classes.
- [ ] Quantify missing fields and report-text availability without treating missing values as negative findings.
- [ ] Check for leakage between input text, report targets, pathology labels, and derived annotations.
- [ ] Produce a de-identified manifest containing only the minimum fields required for reproducible experiments.

## Important data semantics

Missing or unrecorded values must remain distinct from explicit negative findings. In particular, a value meaning "no" must not be used to encode an unrecorded field.

The train/validation/test split must be performed at patient level, not image or row level.

## Data handling

Do not copy source records, images, masks, pathology workbooks, or patient-level manifests into Git. Keep them in the approved access-controlled storage location and mount or download them only in an authorized runtime.


## Snapshot from the initial connection check (2026-12-10)

- The image/annotation directory contains 392 case-number folders and three additional top-level files (two Python utilities and one Excel index).
- The outpatient JSON export contains 392 records. Its record fields include `病例号` and `门诊初诊文本`.
- The ultrasound JSON export contains 392 records. Its record fields include `编号`, `slots`, `eval_labels`, `cot_ultrasound_text`, `flags`, and `raw_findings`.
- The outpatient Excel export exposes a case-number column and a natural-language first-visit text column.
- The ultrasound Excel export contains structured ultrasound descriptors, evaluation flags, CDFI-related fields, and raw findings.
- A sampled case folder contains an `.nrrd` file, a `.seg.nrrd` file, and a PNG whose filename begins with `CDFI_`.

The counts above are directory/record counts, not a verified count of unique patients or a verified one-to-one join. Do not infer patient count or image-label pairing from equal totals alone.

## Open questions

1. Confirm whether the `CDFI_*.png` files are the intended model input images, additional Doppler images, or previews of the NRRD source data. The current task specification describes an ultrasound image plus its tumor mask; the exact pairing and image modality remain to be confirmed.
2. Confirm whether the NRRD image and segmentation are the authoritative image-mask pair and whether they are 2D or 3D.
3. Confirm the intended report target fields and whether CDFI descriptors are target text only or also available model inputs.

Two existing utility scripts in the image directory use hard-coded Windows paths. Treat them as reference utilities only; refactor paths into configuration/CLI arguments before reuse.
