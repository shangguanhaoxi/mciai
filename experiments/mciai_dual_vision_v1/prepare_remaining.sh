#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=/content/drive/MyDrive/data
DST=/content/mciai_dataset
if [ ! -s "$DST/manifest.csv" ] || [ ! -s "$DST/splits.json" ]; then
    python -u experiments/qwen35_baseline/stage_dataset.py \
        --source-manifest "$SRC/experiments/qwen35_baseline/data_manifest/manifest.csv" \
        --source-splits "$SRC/experiments/qwen35_baseline/data_manifest/splits.json" \
        --output-dir "$DST" --workers 4
fi
mkdir -p "$DST/experiments/qwen35_baseline/data_manifest" "$SRC/experiments/mciai_dual_vision_v1"
ln -sfnT "$DST/images" "$DST/重新标注_按编号整理"
ln -sfnT "$DST/manifest.csv" "$DST/experiments/qwen35_baseline/data_manifest/manifest.csv"
ln -sfnT "$DST/splits.json" "$DST/experiments/qwen35_baseline/data_manifest/splits.json"
ln -sfnT "$SRC/Qwen3.5-9B" "$DST/Qwen3.5-9B"
ln -sfnT "$SRC/experiments/mciai_dual_vision_v1" "$DST/experiments/mciai_dual_vision_v1"
python -u experiments/mciai_dual_vision_v1/stage_aux.py --source-root "$SRC" --data-root "$DST" --workers 4
echo 'All remaining-group data staged.'
