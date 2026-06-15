#!/bin/bash
# Usage: bash run.sh <scene_name> [dense]
set -e
SCENE="$1"
if [ -z "$SCENE" ]; then echo "Usage: bash run.sh <scene_name> [dense]"; exit 1; fi

if [ "$2" = "dense" ]; then
    python -u run_ba_dense.py --scene "input/$SCENE"
else
    python -u run_ba.py --scene "input/$SCENE"
    python evaluate.py "$SCENE"
    python plot_trajectory.py --scene "$SCENE"
fi

echo "Done."
