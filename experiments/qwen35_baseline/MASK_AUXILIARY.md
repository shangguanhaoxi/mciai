# Qwen3.5 Mask Auxiliary-Supervision Variant

This is a separate experimental variant. It does not change the original no-mask baseline data path or its evaluation interface.

## Method

The model receives only the outpatient text, gland code, and CDFI image. The training dataset additionally reads the corresponding binary lesion mask from the .seg.nrrd file, but the mask is never inserted into the Qwen prompt or model input.

The Qwen3.5 Vision Encoder returns patch-level last_hidden_state before its spatial Patch Merger. image_grid_thw is used to reconstruct the patch grid. A lightweight decoder predicts a binary lesion mask from that grid.

The same Qwen visual Linear layers receive LoRA adapters in this variant. This is important: a decoder-only loss cannot adapt a fully frozen vision encoder. The visual LoRA parameters are optimized jointly with the language-model LoRA parameters and the mask decoder; the pretrained visual base weights remain frozen.

The total training objective is:

\[
L = L_{\mathrm{SFT}} + \lambda_{\mathrm{mask}} L_{\mathrm{mask}}
\]

where:

\[
L_{\mathrm{mask}} = 0.5 L_{\mathrm{BCE}} + 0.5 L_{\mathrm{Dice}}
\]

The default lambda_mask is 0.5. The SFT objective is unchanged from the baseline: one classification example and one joint report/subtype/evidence example per case.

## Mask alignment and validation

The current dataset's segmentation files are single-slice NRRD labelmaps with an [x, y, 1] layout. NRRD data are read in Fortran/index order and transposed once to match the [y, x] image-array convention used by PIL. The loader checks:

- NRRD dimension and [x, y, 1] sizes;
- equality between mask and CDFI image dimensions;
- non-empty, non-all-foreground binary labels;
- presence of the mask file for every training case.

Five real Drive masks (110108, 115155, 116519, 120014, and 128071-1) were inspected: all use unsigned-char, gzip, sizes 224 224 1, and the same positive x/y space directions. Image-mask overlays were visually checked for cases 110108 and 128071-1. This is a useful spot check, not a complete annotation QC audit; review a broader sample of overlays before treating the masks as uniformly aligned across all 392 cases.

## Training-only boundary

- Training split: mask target and mask loss are enabled.
- Validation split: no mask is loaded; early stopping and best-checkpoint selection use SFT validation loss only.
- Test split: the existing evaluate.py is used; no mask is read.
- Inference: the saved language and vision LoRA adapters are used; the mask decoder and mask input are not required.

The final adapter directory contains mask_decoder.pt for reproducibility, but evaluate.py loads the PEFT adapter and does not load or call the decoder.

## Colab commands

Mount Drive in the notebook first, then update the feature branch:

~~~bash
!git fetch origin
!git checkout feature/mask-aux-supervision
!git pull origin feature/mask-aux-supervision
~~~

Install the existing Colab requirements (no additional NRRD package is required; the reader handles the inline gzip/raw NRRD labelmaps used here):

~~~bash
!pip install -r experiments/qwen35_baseline/requirements-colab.txt
~~~

Run a small Mask smoke test on L4:

~~~bash
!python experiments/qwen35_baseline/run_mask_experiment.py \
  --fold 0 \
  --max-train-examples 16 \
  --eval-limit 4 \
  --run-tag mask_smoke \
  --finetune-mode 4bit_qlora
~~~

A smoke test checks that the mask can be read, the spatial feature grid is reconstructed, the mask decoder receives gradients, and visual LoRA receives gradients. It is not a performance result.

Run one full fold:

~~~bash
!python experiments/qwen35_baseline/run_mask_experiment.py \
  --fold 0 \
  --epochs 10 \
  --mask-loss-weight 0.5 \
  --finetune-mode 4bit_qlora
~~~

Run all five folds:

~~~bash
!python experiments/qwen35_baseline/run_mask_experiment.py \
  --all-folds \
  --epochs 10 \
  --mask-loss-weight 0.5 \
  --finetune-mode 4bit_qlora
~~~

The default cap is 10 epochs with epoch-wise validation/checkpointing and early stopping patience 3. The warmup is configured as a 5% ratio. The best checkpoint is selected by validation SFT loss, not by validation mask loss.

## Output isolation

The default run IDs use the tag mask_aux_v1, e.g.:

qwen35_4bit_qlora_mask_aux_v1_seed42_fold0

The no-mask baseline keeps its own v2 run IDs. Do not reuse a run tag across the two variants. Checkpoints include mask_decoder.pt; the final adapter includes the same file alongside the PEFT adapter weights and processor files.

## Experimental caveats

1. The auxiliary loss is applied to the pre-merger patch grid. It supervises spatially indexed visual features, but it does not claim pixel-perfect correspondence between a patch and a single image region.
2. The patch grid is coarse relative to the 224×224 mask. The decoder upsamples the patch features; it cannot recreate image detail absent from those features.
3. The mask weight 0.5 is an initial setting. Inspect the logged lm_loss and mask_loss scales, validation SFT loss, and overfitting before fixing it for final experiments.
4. The current implementation targets one 2D CDFI image and one single-slice mask per case. Multi-frame or volumetric masks are rejected rather than silently reshaped.
5. The original no-mask baseline freezes the Vision Encoder, while this mask variant adds trainable visual LoRA adapters. Therefore, a direct baseline-versus-mask comparison changes two factors: visual adaptation and mask supervision. To attribute a gain specifically to mask supervision, add a third ablation with the same visual LoRA targets but zero mask loss (vision-LoRA-only control) before making that claim.
