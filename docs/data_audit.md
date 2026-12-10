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
