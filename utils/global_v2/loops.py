"""Select image and window retrieval proposals from supplied similarities."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from .scene import check_rotation, sha


class _Rig:
    def __init__(self, views, rig, direction_deg):
        if not isinstance(rig.get("up_sensors"), list):
            raise ValueError("Explicit rig.up_sensors list required, use [] when none face upwards")
        excluded = set(map(str, rig["up_sensors"]))
        self.groups = defaultdict(list)
        self.keys = []
        self.sensor = []
        self.Rcb = []
        self.valid = np.zeros(len(views), dtype=bool)
        self.min_cos = np.cos(np.deg2rad(direction_deg))
        times, seen = {}, set()
        for i, v in enumerate(views):
            if any(v.get(k) is None for k in ("sensor_id", "device_id", "body_id")):
                raise ValueError("Rig needs sensor_id, device_id and synchronized body_id")
            device, sensor = str(v["device_id"]), str(v["sensor_id"])
            key = (device, str(v["body_id"]))
            if (key, sensor) in seen or times.setdefault(key, v["timestamp"]) != v["timestamp"]:
                raise ValueError("Ambiguous rig synchronization")
            seen.add((key, sensor))
            T = np.asarray(rig["T_CB"][sensor], float)
            if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
                raise ValueError("Invalid rig T_CB")
            self.Rcb.append(check_rotation(T[:3, :3]))
            self.keys.append(key)
            self.sensor.append((device, sensor))
            if sensor not in excluded:
                self.groups[key].append(i)
                self.valid[i] = True

    def witness(self, i, j, similarity):
        """Require disjoint physical sensors consistent with the primary direction."""
        excluded = {self.sensor[i], self.sensor[j]}
        # Align the primary cameras' forward and upright axes, then compare the
        # expected direction of the support camera with its observed rig axis.
        relative = self.Rcb[j].T @ self.Rcb[i]
        best = None
        for a in self.groups[self.keys[i]]:
            if self.sensor[a] in excluded:
                continue
            target = relative @ self.Rcb[a][2]
            for b in self.groups[self.keys[j]]:
                if self.sensor[b] in excluded or similarity[a, b] <= similarity.dtype.type(0.60):
                    continue
                cosine = float(target @ self.Rcb[b][2])
                if cosine >= self.min_cos and (best is None or similarity[a, b] > best[0]):
                    angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
                    best = float(similarity[a, b]), a, b, angle
        return best


def select(similarity, names, manifest, *, nms_seconds=1.0, direction_deg=30.0):
    """Top 39 matching and independent top 10 time-suppressed window candidates."""
    scores = np.asarray(similarity)
    n = len(names)
    if scores.shape != (n, n) or scores.dtype.kind != "f" or n < 2:
        raise ValueError("Expected floating-point NxN similarity matrix")
    if not np.isfinite(nms_seconds) or nms_seconds < 0 or not 0 <= direction_deg <= 180:
        raise ValueError("Invalid time suppression or angular tolerance")
    if len(set(names)) != n or any(not x or len(x.split()) != 1 or x.strip() != x for x in names):
        raise ValueError("Expected unique image names without spaces")
    by_name = {v["name"]: v for v in manifest["views"]}
    if len(manifest["views"]) != n or set(by_name) != set(names):
        raise ValueError("Expected one manifest row per matrix image")
    views = [by_name[x] for x in names]
    if any(v.get("timestamp") is None for v in views):
        raise ValueError("Real timestamp in seconds required for every view")
    times = np.asarray([v["timestamp"] for v in views], dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("Invalid timestamp")
    devices = [str(v.get("device_id", "")) for v in views]
    rig = None
    if "rig" in manifest:
        rig = _Rig(views, manifest["rig"], direction_deg)
    elif len(set((d, str(v.get("sensor_id", ""))) for d, v in zip(devices, views))) != 1:
        raise ValueError("Multiple camera streams require explicit rig calibration and synchronization")
    allowed = rig.valid if rig else np.ones(n, bool)
    visual, windows = [], []
    for i in range(n):
        row = scores[i]
        if (
            not np.isfinite(row).all()
            or np.abs(row).max() > 1.00001
            or not np.allclose(row, scores[:, i], atol=1e-6, rtol=0)
        ):
            raise ValueError("Require a finite symmetric similarity matrix with values in [-1,1]")
        if not allowed[i]:
            continue
        # One chronological direction per unordered pair prevents reverse
        # queries from bypassing the per-anchor top-k and NMS policies.
        candidates = np.flatnonzero(allowed & (times - times[i] > 5.0) & (row > scores.dtype.type(0.75)))
        matches, accepted_times = 0, []
        for j in sorted(candidates.tolist(), key=lambda x: (-row[x], names[x])):
            if matches == 39 and len(accepted_times) == 10:
                break
            entry = dict(
                images=[names[i], names[j]],
                score=float(row[j]),
                timestamps=[float(times[i]), float(times[j])],
            )
            if rig:
                pair = rig.witness(i, j, scores)
                if pair is None:
                    continue
                score, a, b, angle = pair
                entry.update(
                    witness=[names[a], names[b]], witness_score=score, direction_error_deg=angle
                )
            if matches < 39:
                visual.append(entry)
                matches += 1
            if len(accepted_times) < 10 and all(
                device != devices[j] or abs(t - times[j]) > nms_seconds for device, t in accepted_times
            ):
                windows.append(entry)
                accepted_times.append((devices[j], times[j]))
    return visual, windows


def retrieve(similarity, manifest, output, *, nms_seconds=1.0, direction_deg=30.0, memory_mb=4096):
    """Write only proposals, never two-view matches or synthetic loop scores."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with zipfile.ZipFile(similarity) as archive:
        size = sum(x.file_size for x in archive.infolist())
    if not np.isfinite(memory_mb) or memory_mb <= 0 or size > memory_mb * 2**20:
        raise MemoryError("Similarity archive exceeds --memory_mb")
    metadata = json.loads(Path(manifest).read_text())
    with np.load(similarity, allow_pickle=False) as data:
        names = list(map(str, data["image_names"]))
        estimate = size + len(names) * 49 * 4096
        if estimate > memory_mb * 2**20:
            raise MemoryError("Estimated similarity and candidate buffers exceed --memory_mb")
        visual, windows = select(
            data["similarity"], names, metadata, nms_seconds=nms_seconds, direction_deg=direction_deg
        )
        source = str(data["source"].item()) if "source" in data else "external_unspecified"
    report = dict(
        source=source,
        similarity_sha256=sha(similarity),
        manifest_sha256=sha(manifest),
        policy="rig_witness" if "rig" in metadata else "single_camera",
        min_time_seconds=5.0,
        main_threshold=0.75,
        witness_threshold=0.60,
        visual_topk=39,
        window_topk=10,
        nms_seconds=nms_seconds,
        direction_tolerance_deg=direction_deg,
        estimated_bytes=estimate,
        visual_pairs=len(visual),
        window_candidates=len(windows),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        tmp = Path(d) / "out"
        tmp.mkdir()
        with (tmp / "pairs.txt").open("w") as f:
            for pair in visual:
                f.write(" ".join(pair["images"]) + "\n")
        for name, contents in [
            ("retrieval.json", report),
            ("visual.json", visual),
            ("window_candidates.json", windows),
        ]:
            with (tmp / name).open("w") as f:
                json.dump(contents, f, indent=2, allow_nan=False)
        if output.exists():
            raise FileExistsError(output)
        tmp.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--similarity", required=True, help="NPZ with image_names and similarity")
    parser.add_argument("--manifest", required=True, help="View timestamps and optional calibrated rig")
    parser.add_argument("--output", required=True, help="New proposal directory")
    parser.add_argument("--nms_seconds", type=float, default=1.0)
    parser.add_argument("--direction_deg", type=float, default=30.0)
    parser.add_argument("--memory_mb", type=int, default=4096)
    print(json.dumps(retrieve(**vars(parser.parse_args(argv)))))


if __name__ == "__main__":
    main()
