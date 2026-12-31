"""Refine predicted camera-Z without updating the sparse model or consuming GT."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..pipeline import publish, resources
from ..report import dump
from ..scene import sha
from . import affine, inputs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--sparse_model", dest="model", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New result directory"
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--confidence",
        choices=("auto", "probability", "omega", "score", "none"),
        default="auto",
    )
    parser.add_argument("--memory_mb", type=int, default=8192)
    parser.add_argument(
        "--method",
        choices=("scale", "affine", "inverse", "four_param", "grid", "joint"),
        default="affine",
    )
    parser.add_argument(
        "--four_param_init",
        action="store_true",
        help="Fit a ray-preserving four-parameter depth map before grid or joint",
    )
    parser.add_argument(
        "--holdout_mod",
        type=int,
        metavar="N",
        help="For evaluation, exclude complete tracks with point3D_id %% N == 0",
    )
    parser.add_argument(
        "--regularize", action="store_true", help="Penalize affine log depth changes"
    )
    parser.add_argument("--grid", type=int, choices=(1, 16, 32))
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--neighbors", type=int, help="Maximum target views per source in joint mode"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    if args.holdout_mod is not None and args.holdout_mod < 2:
        parser.error("--holdout_mod must be at least 2")
    if args.four_param_init and args.method not in ("grid", "joint"):
        parser.error("--four_param_init requires grid or joint")
    if args.regularize and args.method not in ("affine", "inverse"):
        parser.error("--regularize requires affine or inverse")
    if args.neighbors is not None and args.method != "joint":
        parser.error("--neighbors requires joint")
    if args.method not in ("grid", "joint") and any(
        x is not None for x in (args.grid, args.steps, args.device)
    ):
        parser.error("--grid, --steps and --device require grid or joint")
    args.neighbors = 5 if args.neighbors is None else args.neighbors
    args.steps = 240 if args.steps is None else args.steps
    if min(args.memory_mb, args.neighbors, args.steps) < 1:
        parser.error("Memory budget, neighbors and steps must be positive")
    if args.method in ("grid", "joint"):
        args.grid = args.grid or (16 if args.method == "grid" else 32)
        args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable, select --device cpu")
    return args


def optimize(args, data, summary):
    method = args.method
    control = {}
    if method == "four_param" or args.four_param_init:
        fits = [view["four_param"] for view in summary["views"]]
        control["theta"] = np.array([fit["theta"] for fit in fits])
        control["d_ref"] = np.array([fit["d_ref"] for fit in fits], dtype=float)
        if method == "four_param":
            return data["base_z"], control
        control["depth_init"] = data["base_z"]
    if method != "scale" and not len(data["anchors"]):
        raise ValueError(
            "No valid SfM depth anchors. Use --method four_param or scale without a grid."
        )
    if method in ("affine", "inverse"):
        depth, params, status = affine.refine(
            data, inverse=method == "inverse", regularize=args.regularize
        )
        for view, state in zip(summary["views"], status):
            view["affine_status"] = state
        summary.update(
            regularize=args.regularize, scale_fallbacks=len(status) - status.count("ok")
        )
        return depth, {"affine_ab": params}

    if method in ("grid", "joint"):
        from .grid import refine

        field, stats = refine(
            data, args.grid, method == "joint", args.steps, args.device
        )
        control["log_grid"] = field
        summary.update(
            grid=args.grid, steps=args.steps, optimizer=stats, device=args.device
        )
        if method == "joint":
            summary.update(neighbors=args.neighbors)

    depth = np.zeros_like(data["raw"], dtype=np.float32)
    for i, scale in enumerate(data["scales"]):
        z = (
            data["base_z"][i].astype(float)
            if "base_z" in data
            else data["raw"][i].astype(float) * scale
        )
        if "log_grid" in control:
            f = torch.from_numpy(field[i]).double()[None, None]
            shift = F.interpolate(f, size=z.shape, mode="bilinear", align_corners=False)
            z *= np.exp(shift[0, 0].numpy())
        depth[i] = np.where(data["valid"][i], z, 0)
    return depth, control


def main(argv=None):
    args = parse_args(argv)
    start = time.perf_counter()
    with publish(args.output) as out:
        data, summary = inputs.prepare(args)
        depth, params = optimize(args, data, summary)
        valid = data["valid"]
        if (
            not np.isfinite(depth).all()
            or np.any(depth[valid] <= 0)
            or np.any(depth[~valid] != 0)
        ):
            raise ValueError("Invalid refined depth or mask")
        path = out / "depth.npz"
        np.savez(
            path,
            depth=depth,
            valid=valid,
            image_names=data["names"],
            scales=data["scales"],
            units=summary["units"],
            K_grid=data["K"],
            A_depth=data["Ad"],
            Rcw=data["R"],
            centers=data["C"],
            **params,
        )
        inputs.check_sources(args, summary)
        summary.update(
            method=args.method,
            seconds=time.perf_counter() - start,
            **resources(),
            depth_sha256=sha(path),
            valid_pixels=int(valid.sum()),
        )
        dump(out / "depth.json", summary)
    print(f"Published {len(depth)} depth maps in {args.output} ({args.method})")


if __name__ == "__main__":
    main()
