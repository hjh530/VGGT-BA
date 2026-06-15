#!/bin/bash
# Usage: bash run.sh <scene_name> [dense]
set -e
SCENE="$1"
if [ -z "$SCENE" ]; then echo "Usage: bash run.sh <scene_name> [dense]"; exit 1; fi

SUB=sparse
if [ "$2" = "dense" ]; then
    SUB=dense
    python -u run_ba_dense.py --scene "input/$SCENE"
else
    python -u run_ba.py --scene "input/$SCENE"
fi

python evaluate.py "$SCENE" "$SUB"
python plot_trajectory.py --scene "$SCENE" --sub "$SUB"

echo "Done. Output: output/$SCENE/$SUB/0/"
