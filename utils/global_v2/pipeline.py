"""Explicit, resumable stages. Each new run owns a fresh directory."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import resource
import shutil
import tempfile
import time

import numpy as np
import pycolmap
import scipy
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import matching, model, rotation, solver, tracks as tr
from .report import dump, report
from .scene import Scene, sha

STAGES = (
    "prediction",
    "pairs",
    "matches",
    "verification",
    "ra",
    "tracks",
    "initialization",
    "prefilter",
    "gp",
    "post_gp",
    "fixed",
    "full",
    "first",
    "complete",
    "closure",
    "relocation",
    "refine",
    "final",
    "export",
)


def options(parser):
    g = parser.add_argument_group("Global reconstruction")
    g.add_argument("--pipeline", choices=("legacy", "global_v2"), default="legacy")
    g.add_argument("--manifest")
    g.add_argument("--memory_mb", type=int, default=16384)
    g.add_argument("--confidence", choices=("auto", "score", "probability", "none"), default="auto")
    g.add_argument("--score_scale", type=float, default=1.0)
    g.add_argument("--pair_mode", choices=("geometry", "prior", "union"), default="geometry")
    g.add_argument("--prior_distance", type=float)
    g.add_argument("--loops", help="External loop pair list")
    g.add_argument("--match_cache", help="Read an immutable raw matching run")
    g.add_argument("--resume", help="Read a previous global_v2 run")
    g.add_argument("--resume_after", choices=STAGES[:-1])
    g.add_argument("--stop_after", choices=STAGES, default="export")
    g.add_argument("--report_only", help="Existing run, no inference or optimization")
    g.add_argument("--gt_model", help="Evaluation only, never supplies intrinsics")
    g.add_argument("--no_gt", action="store_true")
    g.add_argument("--dense", action="store_true")
    g.add_argument("--no_gp", action="store_true")
    g.add_argument("--no_completion", action="store_true")
    g.add_argument("--no_ra", action="store_true")
    g.add_argument("--no_refine", action="store_true")
    g.add_argument("--direct_ba", action="store_true", help="Ablation: skip fixed-rotation stage")
    return parser


@contextmanager
def publish(dest):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Output already exists, choose a new directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vggt-", dir=dest.parent) as temp:
        temp = Path(temp)
        yield temp
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        temp.rename(dest)


def resources():
    return dict(
        rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        gpu_peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
    )


def graph_size(n, i, j):
    if not len(i):
        return n
    return int(
        connected_components(
            coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n)),
            directed=False,
            return_labels=False,
        )
    )


def refine_reasons(stages):
    reasons = []
    for row in stages:
        if row["stage"] in ("first", "complete", "closure", "relocation") and row["stats"].get(
            "changed"
        ):
            reasons.append(row["stage"])
        if row["stage"] in ("fixed", "full") and row["stats"].get("pose_changed"):
            reasons.append(row["stage"])
    return reasons


class Reconstruction:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.s = s = Scene(args)
        self.R, self.C = s.R.copy(), s.C.copy()
        self.X, self.tracks = np.empty((0, 3)), []
        self.core, self.banned = set(), set()
        self.source = "prediction"
        self.status = ["predicted"] * len(s.names)
        self.components = None
        self.meta = dict(
            names=s.names,
            views=s.views,
            ids=s.ids,
            camera_ids=s.cam_ids,
            body=s.body,
            units="m" if s.metric else "model",
            rig=s.rig,
            Rcb=s.Rcb,
            tcb=s.tcb,
            K=s.K,
            radial=s.radial,
            A_depth=s.Ad,
            A_feature=s.Af,
            wh=s.sizes,
            calibration="explicit" if s.explicit else "group median",
            calibration_stats=s.calibration_stats,
            confidence=s.conf_mode,
            score_scale=s.conf_scale,
            confidence_percentiles=s.conf_stats,
            score_mapping="uncalibrated p=max(score,0)/(max(score,0)+scale)"
            if s.conf_mode == "score"
            else None,
            versions=dict(
                scipy=scipy.__version__,
                numpy=np.__version__,
                pycolmap=pycolmap.__version__,
                torch=str(torch.__version__),
            ),
            stages=[],
            frontend=args.features,
            pair_mode=args.pair_mode,
            config={
                k: getattr(args, k)
                for k in (
                    "memory_mb",
                    "sp_res",
                    "prior_distance",
                    "no_gp",
                    "no_ra",
                    "no_completion",
                    "direct_ba",
                    "no_refine",
                    "stop_after",
                    "skip_point_coloring",
                )
            },
            implementation={f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
            predictions_sha256=sha(s.pred),
            manifest_sha256=sha(args.manifest) if args.manifest else None,
        )

    def record(self, name, stats, start):
        s = self.s
        rc, cc = s.camera_poses(self.R, self.C)
        lengths = np.array(list(map(len, self.tracks)), int)
        obs = np.array([o for track in self.tracks for o in track], np.int32).reshape(-1, 2)
        if len(obs):
            pid = np.repeat(np.arange(len(lengths)), lengths)
            is_ground = np.array([n.startswith("Terr_") for n in s.names])
            grounds = np.bincount(pid, weights=is_ground[obs[:, 0]])
            cross = int(((grounds > 0) & (grounds < lengths)).sum())
            first = s.body[obs[np.r_[0, lengths.cumsum()[:-1]], 0]]
            self.components = graph_size(len(self.C), first[pid], s.body[obs[:, 0]])
        else:
            cross = 0
        pixels = None
        if len(self.X):
            err = np.empty(len(obs))
            order = np.argsort(obs[:, 0], kind="stable")
            for sel in np.split(order, np.flatnonzero(np.diff(obs[order, 0])) + 1):
                i = obs[sel[0], 0]
                xyz = (self.X[pid[sel]] - cc[i]) @ rc[i].T
                with np.errstate(invalid="ignore", divide="ignore"):
                    err[sel] = np.linalg.norm(s.project(i, xyz) - s.kp[i][obs[sel, 1]], axis=1)
            if np.isfinite(err).any():
                pixels = np.percentile(err[np.isfinite(err)], [50, 90])
        support = np.bincount(obs[:, 0], minlength=len(s.names))
        if "optimized_bodies" in stats:
            optimized = set(stats["optimized_bodies"])
            self.status = ["optimized" if b in optimized else "fixed" for b in s.body]
        elif name == "ra" and "unsupported_bodies" in stats:
            self.status = [
                "predicted" if b in stats["unsupported_bodies"] else "rotation_only" for b in s.body
            ]
        if name in ("final", "export") and (
            self.components != 1 or np.any(np.bincount(s.body, weights=support) == 0)
        ):
            raise ValueError(
                f"Unobservable final model, components={self.components}, support={support}"
            )
        state = self.out / ("matches_pose.npz" if name == "matches" else name + ".npz")
        np.savez(
            state,
            R=self.R,
            C=self.C,
            Rc=rc,
            Cc=cc,
            X=self.X,
            observations=obs,
            ends=lengths.cumsum(),
            banned=np.asarray(sorted(self.banned), np.int32).reshape(-1, 2),
            core=np.asarray(sorted(self.core), np.int32).reshape(-1, 2),
        )
        stage = dict(
            stage=name,
            status="skipped" if "skip" in stats else "completed",
            pose_source=self.source,
            file=state.name,
            sha256=sha(state),
            stats=stats,
            input=len(s.names),
            registered=sum(v in ("optimized", "fixed") for v in self.status),
            optimized=self.status.count("optimized"),
            status_by_view=self.status,
            support=support,
            components=self.components,
            tracks=len(lengths),
            observations=len(obs),
            mean_length=lengths.mean() if len(lengths) else None,
            cross_air_ground=cross,
            pixel_median=pixels[0] if pixels is not None else None,
            pixel_p90=pixels[1] if pixels is not None else None,
            matching=self.args.features,
            seconds=time.perf_counter() - start,
            **resources(),
        )
        self.meta["stages"].append(stage)
        print(
            f"{name}: {stage['status']}, {len(lengths)} tracks, {len(obs)} observations, "
            f"{stage['seconds']:.2f}s",
            flush=True,
        )

    def raw(self):
        s = self.s
        self.matches, stats = matching.raw_cache(s, self.args, self.sources, self.out)
        self.meta["cache_sha256"] = sha(self.out / "matches.json")
        count = sum(map(len, self.matches.values()))
        stats.update(
            raw_matches=count,
            empty_pairs=sum(not len(v) for v in self.matches.values()),
            feature_counts=list(map(len, s.kp)),
        )
        # Graph arrays, temporary sorting buffers, feature ownership and Python observation lists.
        self.reserve = s.base + count * 72 + sum(map(len, s.kp)) * 48
        s.budget(self.reserve + count * 384, "verified graph and copies")
        return stats

    def restore(self, src):
        src = Path(src)
        old = json.loads((src / "run.json").read_text())
        end = self.args.resume_after or old["stages"][-1]["stage"]
        if end == "export" or STAGES.index(end) >= STAGES.index(self.args.stop_after):
            raise ValueError("Resume must precede stop_after. Specify --resume_after")
        n = STAGES.index(end) + 1
        if [a["stage"] for a in old["stages"][:n]] != list(STAGES[:n]):
            raise ValueError("Missing requested checkpoint")
        for k in (
            "predictions_sha256",
            "manifest_sha256",
            "frontend",
            "pair_mode",
            "confidence",
            "score_scale",
            "camera_ids",
            "implementation",
        ):
            if old[k] != self.meta[k]:
                raise ValueError(f"Checkpoint mismatch in {k}")
        for switch, stage in [
            ("no_ra", "ra"),
            ("no_gp", "gp"),
            ("direct_ba", "fixed"),
            ("no_completion", "complete"),
            ("no_refine", "refine"),
        ]:
            if STAGES.index(stage) < n and self.meta["config"][switch] != old["config"][switch]:
                raise ValueError(f"Cannot change --{switch} after {stage}, resume earlier")
        for k in ("K", "A_feature", "A_depth", "radial", "ids"):
            if not np.array_equal(old[k], self.meta[k]):
                raise ValueError(f"Checkpoint calibration mismatch in {k}")
        for stage in old["stages"][:n]:
            file = src / stage["file"]
            if file.parent != src or sha(file) != stage["sha256"]:
                raise ValueError("Invalid checkpoint checksum")
            shutil.copyfile(file, self.out / file.name)
            stage["restored"] = True
            self.meta["stages"].append(stage)
        self.s.budget(self.s.base + file.stat().st_size * 24, "restore checkpoint")
        with np.load(file, allow_pickle=False) as data:
            self.R, self.C, self.X = data["R"], data["C"], data["X"]
            self.tracks = (
                [
                    [tuple(o) for o in a.tolist()]
                    for a in np.split(data["observations"], data["ends"][:-1])
                ]
                if len(data["ends"])
                else []
            )
            self.banned, self.core = map(lambda k: set(map(tuple, data[k].tolist())), ("banned", "core"))
        self.source, self.status, self.components = (
            stage["pose_source"],
            stage["status_by_view"],
            stage["components"],
        )
        if n >= 2:
            self.sources = matching.proposals(self.s, self.args)
            self.save_pairs()
            if sha(self.out / "pairs.json") != old["pairs_sha256"]:
                raise ValueError("Candidate graph changed")
        if n >= 3:
            if sha(src / "matches.json") != old["cache_sha256"]:
                raise ValueError("Cache metadata mismatch")
            self.args.match_cache = src
            self.raw()
        if n >= 4:
            shutil.copyfile(src / "angular_diagnostic.json", self.out / "angular_diagnostic.json")
            if sha(src / "two_view.json") != old["measurements_sha256"]:
                raise ValueError("Two-view checksum mismatch")
            self.measurements = json.loads((src / "two_view.json").read_text())
            self.edges = rotation.verified_edges(self.matches, self.measurements)
            self.save_edges()
        return n

    def save_pairs(self):
        s = self.s
        dump(self.out / "pairs.json", [[i, j, a] for (i, j), a in self.sources.items()])
        self.meta["pairs_sha256"] = sha(self.out / "pairs.json")
        (self.out / "candidate_pairs.txt").write_text(
            "".join(f"{s.names[i]} {s.names[j]}\n" for i, j in self.sources)
        )

    def save_edges(self):
        dump(self.out / "two_view.json", self.measurements)
        self.meta["measurements_sha256"] = sha(self.out / "two_view.json")
        for a in self.edges.values():
            a.flags.writeable = False

    def solve(self, name):
        a = self.args
        if (name == "gp" and a.no_gp) or (name == "fixed" and a.direct_ba):
            return dict(skip="ablation")
        reasons = refine_reasons(self.meta["stages"])
        if name == "refine" and (a.no_refine or not reasons):
            return dict(skip="ablation" if a.no_refine else "unchanged")
        old_r, old_c = self.R, self.C
        extra = self.s.limit - self.reserve - sum(map(len, self.tracks)) * 256
        self.R, self.C, self.X, stats = solver.solve(
            self.s, self.R, self.C, self.X, self.tracks, name, memory_mb=extra / 2**20
        )
        stats["pose_changed"] = bool(
            np.max(np.abs(self.C - old_c)) > 1e-9 or np.max(np.abs(self.R - old_r)) > 1e-9
        )
        if name == "refine":
            stats["triggers"] = reasons
        self.source = name
        return stats

    def step(self, name):
        s, a = self.s, self.args
        if name == "prediction":
            return dict(source="global predictions", windows="not applicable")
        if name == "pairs":
            self.sources = matching.proposals(s, a)
            self.save_pairs()
            i, j = np.array(list(self.sources)).T
            self.components = graph_size(len(s.names), i, j)
            return dict(
                pairs=len(i),
                max_degree=np.bincount(np.r_[i, j]).max(),
                sources=dict(Counter(k for v in self.sources.values() for k in v)),
            )
        if name == "matches":
            return self.raw()
        if name == "verification":
            self.edges, self.measurements, stats = rotation.verify(s, self.R, self.C, self.matches)
            self.save_edges()
            from .diagnostic import angular_gate

            diagnostic = angular_gate(s, self.matches)
            dump(self.out / "angular_diagnostic.json", diagnostic)
            stats["prior_gate_passed"] = diagnostic["passed"]
            stats["prior_gate_applied"] = False
            if not self.edges:
                raise ValueError("No visually usable pairs")
            i, j = np.array(list(self.edges)).T
            self.components = graph_size(len(self.C), s.body[i], s.body[j])
            return stats
        if name == "ra":
            if a.no_ra:
                return dict(skip="ablation")
            self.R, self.C, stats = rotation.average(s, self.R, self.C, self.measurements)
            self.components = stats["components_after"]
            self.source = name
            return stats
        if name == "tracks":
            self.tracks, stats = tr.build_tracks(s, self.R, self.C, self.edges)
        elif name == "initialization":
            self.X, self.tracks, stats = tr.depth_initialization(s, self.R, self.C, self.tracks)
        elif name == "prefilter":
            self.X, self.tracks, stats = tr.prefilter(s, self.R, self.C, self.X, self.tracks)
        elif name in ("gp", "fixed", "full", "refine"):
            return self.solve(name)
        elif name in ("first", "post_gp", "final"):
            self.X, self.tracks, banned, stats = tr.filter_points(
                s, self.R, self.C, self.X, self.tracks, "gp" if name == "post_gp" else name
            )
            if name == "first":
                self.banned = banned
                self.core = {o for t in self.tracks for o in t}
        elif name == "complete":
            if a.no_completion:
                return dict(skip="ablation")
            self.X, self.tracks, stats = tr.complete_merge(
                s, self.R, self.C, self.X, self.tracks, self.edges, self.banned
            )
        elif name == "closure":
            if a.no_completion:
                return dict(skip="ablation")
            self.X, self.tracks, stats = tr.close_new(
                s, self.X, self.tracks, self.edges, self.banned, self.core
            )
        elif name == "relocation":
            if not s.rig or not s.metric or not s.relocation:
                return dict(
                    skip="requires explicit asynchronous calibrated metric rig and reference stream"
                )
            from .relocation import relocate

            s.scale_observable = self.meta["stages"][STAGES.index("full")]["stats"]["gauge"][
                "scale_observable"
            ]
            self.R, self.C, self.X, self.tracks, stats = relocate(
                s, self.R, self.C, self.X, self.tracks, self.edges, self.banned
            )
            if stats.get("status") == "skipped":
                stats["skip"] = stats["reason"]
            if stats.get("changed"):
                self.source = name
        elif name == "export":
            s.budget(
                self.reserve
                + sum(map(len, self.tracks)) * 640
                + len(self.X) * 2600
                + int(s.sizes.prod(1).max()) * 16,
                "export and round-trip",
            )
            return model.export(
                s, self.R, self.C, self.X, self.tracks, self.out, not a.skip_point_coloring
            )
        else:
            raise ValueError(name)
        if not self.tracks:
            raise ValueError(f"{name}: no valid tracks: {stats}")
        return stats


def run(args):
    if args.no_gt and args.gt_model:
        raise ValueError("Select either --no_gt or --gt_model")
    if not args.output:
        raise ValueError("Specify a new --output directory")
    gt = (
        None if args.no_gt else (Path(args.gt_model) if args.gt_model else Path(args.scene) / "sparse/1")
    )
    if gt and not args.gt_model and not (gt / "images.bin").is_file():
        gt = None
    with publish(args.output) as out:
        if args.report_only:
            if args.resume or args.dense or args.match_cache:
                raise ValueError("Report-only mode does not run the pipeline")
            report(args.report_only, out, gt)
            return
        start = time.perf_counter()
        runner = Reconstruction(args, out)
        first = runner.restore(args.resume) if args.resume else 0
        for name in STAGES[first : STAGES.index(args.stop_after) + 1]:
            begin = start if name == "prediction" else time.perf_counter()
            stats = runner.step(name)
            runner.record(name, stats, begin)
        if args.dense:
            if args.stop_after != "export":
                raise ValueError("Densification requires export")
            from .dense import densify

            runner.meta["dense"] = densify(runner.s, out, out / "dense")
        runner.meta.update(seconds=time.perf_counter() - start, **resources())
        runner.meta["missing_stages"] = list(STAGES[len(runner.meta["stages"]) :])
        runner.meta["output_checksums"] = {p.name: sha(p) for p in out.glob("*.bin")}
        dump(out / "run.json", runner.meta)
        scores = report(out, out, gt)
        print(
            "Last stage",
            scores[-1]["stage"],
            "common",
            scores[-1]["common"],
            "Sim(3) ATE",
            scores[-1].get("sim3_ate", "not evaluated"),
        )
    print("Published", args.output)
