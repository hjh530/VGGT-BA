"""Replay one snapshot in isolated processes with the same GT and 32 MiB budget.

Run from the workspace with
python experiments/benchmark_global_report.py output/association_fix/memory
"""

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc

BASE = "2f296b0ccc1af285434cbe6f8dfb3d1524d14fd6"


def snapshot(src, n):
    import numpy as np
    from utils import colmap
    from utils.global_v2.scene import sha

    src.mkdir()
    ids = list(range(1, n + 1))
    names = [f"im{i}.jpg" for i in ids]
    C = np.random.default_rng(100).normal(size=(n, 3))
    np.savez(src / "pose.npz", Rc=np.tile(np.eye(3), (n, 1, 1)), Cc=C)
    info = dict(
        stage="prediction",
        pose_source="prediction",
        file="pose.npz",
        sha256=sha(src / "pose.npz"),
        status_by_view=["predicted"] * n,
        support=[0] * n,
    )
    meta = dict(
        names=names,
        ids=ids,
        camera_ids=[1] * n,
        views=[dict(name=v) for v in names],
        units="model",
        stages=[info],
    )
    (src / "run.json").write_text(json.dumps(meta))
    gt = {
        i: colmap.Image(
            i, np.array([1.0, 0, 0, 0]), -c, 1, name, np.empty((0, 2)), np.empty(0, int)
        )
        for i, name, c in zip(ids, names, C)
    }
    colmap.write_images_binary(gt, src / "images.bin")


def measure(root, n, version):
    # Spawn a new interpreter per run. Include loaded libraries in RSS but start
    # tracing only after import and synthetic input construction.
    sys.path.insert(0, str(Path.cwd()))
    from run_ba import parse_args
    from utils.global_v2 import pipeline

    src, out = root / str(n), root / f"{version}_{n}"
    if version == "baseline":
        snapshot(src, n)
    args = parse_args(
        [
            "--pipeline",
            "global_v2",
            "--report_only",
            str(src),
            "--gt_model",
            str(src),
            "--output",
            str(out),
            "--memory_mb",
            "32",
        ]
    )
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    start = time.perf_counter()
    tracemalloc.start()
    pipeline.run(args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    seconds = time.perf_counter() - start
    row = json.loads((out / "report.json").read_text())["stages"][0]
    pairs = n * (n - 1)
    result = dict(
        code=BASE if version == "baseline" else "workspace",
        n=n,
        memory_mb=32,
        seconds=seconds,
        traced_peak_bytes=peak,
        rss_before_peak_bytes=before,
        rss_peak_bytes=rss,
        gpu_used=False,
        rre_deg=row["rre_deg"],
        rte_deg=row["rte_deg"],
        zero_baselines=row["zero_baselines"],
        rre_count=row.get("rre_count", pairs),
        rte_count=row.get("rte_count", pairs - row["zero_baselines"]),
    )
    if version != "baseline":
        assert result["rre_count"] == pairs == row["rte_count"]
        assert peak <= 32 * 2**20 and row["estimated_peak_bytes"] <= 32 * 2**20
    print(json.dumps(result))


def compare(root):
    root.mkdir(parents=True)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    results = []
    with tempfile.TemporaryDirectory() as old:
        archive = subprocess.check_output(["git", "archive", BASE, "utils", "run_ba.py"])
        subprocess.run(["tar", "-xf", "-", "-C", old], input=archive, check=True)
        for n in [400, 800, 1600]:
            for version, cwd in [("baseline", old), ("current", Path.cwd())]:
                cmd = [sys.executable, str(Path(__file__).resolve()), str(root), str(n), version]
                result = json.loads(subprocess.check_output(cmd, cwd=cwd, env=env))
                print(result, flush=True)
                results.append(result)
            for name in ["rre_deg", "rte_deg", "zero_baselines", "rre_count", "rte_count"]:
                assert results[-1][name] == results[-2][name]
    (root / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        compare(root)
    else:
        measure(root, int(sys.argv[2]), sys.argv[3])
