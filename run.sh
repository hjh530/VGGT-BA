#!/bin/bash
# Usage: bash run.sh <scene_name> [dense|global_v2] [options for global_v2]
set -euo pipefail
SCENE="${1:-}"
if [ -z "$SCENE" ]; then echo "Usage: bash run.sh <scene_name> [dense|global_v2]"; exit 1; fi
SUB=sparse
case "${2:-}" in
    global_v2)
        shift 2
        exec python -u run_ba.py --pipeline global_v2 --scene "input/$SCENE" \
            --output "output/${SCENE}_global_v2" "$@"
        ;;
    dense)
        SUB=dense
        python -u run_ba_dense.py --scene "input/$SCENE"
        ;;
    ""|legacy)
        python -u run_ba.py --scene "input/$SCENE"
        ;;
    *) echo "Unknown pipeline $2" >&2; exit 2 ;;
esac

if [ -f "input/$SCENE/sparse/1/images.bin" ]; then
    python evaluate.py "$SCENE" "$SUB"
    python plot_trajectory.py --scene "$SCENE" --sub "$SUB"
fi
echo "Done. Output: output/$SCENE/$SUB/0/"
