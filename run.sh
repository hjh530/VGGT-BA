#!/bin/bash
set -e
SCENE="$1"
if [ -z "$SCENE" ]; then echo "Usage: bash run.sh <scene_name>"; exit 1; fi

python -u run_ba.py --scene "input/$SCENE"
python evaluate.py "$SCENE"
python plot_trajectory.py --scene "$SCENE"
