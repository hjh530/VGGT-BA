#!/bin/bash
# VGGT-BA + 3DGS Training
# Usage: bash run_3dgs.sh <scene> [mode]
#   bash run_3dgs.sh lib vanilla
#   bash run_3dgs.sh test mcmc_pose
set -e
SCENE="${1:-test}"
MODE="${2:-vanilla}"
shift 2 2>/dev/null || true

ROOT="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH=/mnt/hdd1/hjh/.conda/envs/VGGT-GA/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

INPUT="$(cd "$ROOT/../input" && pwd)/${SCENE}"
OUTPUT="$(cd "$ROOT/../output" && pwd)/${SCENE}/3dgs_${MODE}"

echo "Scene: ${INPUT}"
echo "Mode:  ${MODE}"
echo "Output: ${OUTPUT}"

python -u "${ROOT}/train_vggt.py" \
    --mode "${MODE}" \
    --source_path "${INPUT}" \
    --model_path "${OUTPUT}" \
    --iterations 30000 \
    "$@"
