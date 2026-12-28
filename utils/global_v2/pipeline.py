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

ASSOCIATION_VERSION = 1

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
    g.add_argument(
        "--profile", choices=("mono_raco",), help="Monocular RaCo / LoMa-R with strict global_v2 BA"
    )
    g.add_argument(
        "--ba_kernels",
        choices=("original", "cauchy1"),
        help="Within mono_raco, compare original and 1 px Cauchy full/refine kernels",
    )
    g.add_argument("--pipeline", choices=("legacy", "global_v2"))
    g.add_argument("--manifest")
    g.add_argument("--memory_mb", type=int, default=16384)
    g.add_argument(
        "--confidence", choices=("auto", "score", "probability", "omega", "none"), default="auto"
    )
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
    g.add_argument(
        "--association_policy",
        choices=("strict", "legacy"),
        default="strict",
        help="global_v2 association acceptance. legacy is for controlled comparisons",
    )
    g.add_argument("--no_ra", action="store_true")
    g.add_argument("--no_refine", action="store_true")
    g.add_argument("--direct_ba", action="store_true", help="Ablation: skip fixed-rotation stage")
    # Distinguish explicit legacy switches from defaults without reparsing argv.
    parser.set_defaults(features=None, sp_res=None, max_iter=None, topk=None)
    return parser


def resolve_profile(parser, args):
    """Resolve once, before either legacy or global_v2 validates its own options."""
    args.profile_overrides = {}
    if args.profile == "mono_raco":
        for key, expected in (
            ("pipeline", "global_v2"),
            ("pair_mode", "geometry"),
            ("association_policy", "strict"),
        ):
            if getattr(args, key) not in (None, expected):
                parser.error(f"--profile mono_raco requires --{key} {expected}")
            setattr(args, key, expected)
        for key in ("max_iter", "topk", "merge_radius", "prior_distance"):
            if getattr(args, key) is not None:
                parser.error(f"--{key} is incompatible with --profile mono_raco")
        for key, default in (("features", "raco-dedode-loma-r"), ("ba_kernels", "cauchy1")):
            value = getattr(args, key) or default
            if value != default:
                args.profile_overrides[key] = value
            setattr(args, key, value)
        if args.features != "superpoint" and args.sp_res is not None:
            parser.error("mono_raco detects on native images, --sp_res requires --features superpoint")
        for key in ("no_ra", "no_gp", "direct_ba", "no_completion", "no_refine"):
            if getattr(args, key):
                args.profile_overrides[key] = True
    else:
        if args.ba_kernels is not None:
            parser.error("--ba_kernels requires --profile mono_raco")
        args.pipeline = args.pipeline or "legacy"
        args.features = args.features or "superpoint"
        args.ba_kernels = "original"
    if args.confidence == "omega" and not args.profile:
        parser.error("--confidence omega requires --profile mono_raco")
    for name, default in (("sp_res", 1600), ("topk", 500), ("max_iter", 150)):
        if getattr(args, name) is None:
            setattr(args, name, default)
    return args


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
        stage, stats = row["stage"], row["stats"]
        if stage == "closure" and stats.get("net_changed"):
            reasons.append(stage)
        if stage in ("first", "relocation") and stats.get("changed"):
            reasons.append(stage)
        if stats.get("pose_selection_changed"):
            reasons.append(stage + "_pose_selection")
    return reasons


def _unpack_tracks(data):
    ends, obs = data["ends"], data["observations"]
    if not len(ends):
        return []
    if ends[-1] != len(obs) or (np.diff(np.r_[0, ends]) <= 0).any():
        raise ValueError("Invalid observation offsets, recompute from first")
    return [[tuple(o) for o in a.tolist()] for a in np.split(obs, ends[:-1])]


class Reconstruction:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.s = s = Scene(args)
        self.schedule = solver.stage_config(args.ba_kernels)
        self.R, self.C = s.R.copy(), s.C.copy()
        self.X, self.tracks = np.empty((0, 3)), []
        self.core, self.banned = set(), set()
        self.source = "prediction"
        self.status = ["predicted"] * len(s.names)
        self.components = None
        self.meta = dict(
            profile=args.profile,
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
            score_mapping=s.conf_mapping
            if args.profile
            else (
                "uncalibrated p=max(score,0)/(max(score,0)+scale)" if s.conf_mode == "score" else None
            ),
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
                    "association_policy",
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

        self.meta["config"].update(
            profile=args.profile,
            pipeline=args.pipeline,
            overrides=args.profile_overrides,
            features=args.features,
            frontend=matching.frontend_config(args.profile, args.features),
            pair_mode=args.pair_mode,
            pairing=matching.pair_config(args),
            ba_kernels=args.ba_kernels,
            solver={key: list(value) for key, value in self.schedule.items()},
            confidence=s.conf_mode,
            confidence_requested=args.confidence,
            score_mapping=self.meta["score_mapping"],
            calibration=self.meta["calibration"],
            intrinsics_fixed=True,
            prior_gate_applied=False,
            topk=None,
        )
        if args.profile and args.features != "superpoint":
            self.meta["config"]["sp_res"] = None

    def stage_settings(self, name):
        cfg = self.meta["config"]
        settings = dict(
            profile=self.args.profile,
            pipeline=self.args.pipeline,
            features=self.args.features,
            association_policy=self.args.association_policy,
            confidence=cfg["confidence"],
            calibration=cfg["calibration"],
        )
        if name in self.schedule:
            settings["solver"] = cfg["solver"][name]
        if name == "pairs":
            settings["pairing"] = cfg["pairing"]
        if name == "matches":
            settings["frontend"] = cfg["frontend"]
        return settings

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
        association = {}
        if STAGES.index(name) >= STAGES.index("first"):
            association.update(
                association_version=ASSOCIATION_VERSION, association_stage=name, view_ids=s.ids
            )
            if name != "first":
                association.update(
                    first_sha256=self.meta["stages"][STAGES.index("first")]["sha256"],
                    association_policy=self.args.association_policy,
                )
            if name == "complete":
                association["merge_witnesses"] = np.asarray(
                    [list(w["edge"]) + [w["right"]] for w in stats.get("merge_witnesses", [])], np.int64
                ).reshape(-1, 3, 2)
        np.savez(
            state,
            **association,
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
            effective=self.stage_settings(name),
            pose_updated=bool(
                stats.get("pose_changed")
                or (name == "relocation" and stats.get("changed"))
                or (name == "ra" and np.any(np.asarray(stats.get("change_deg", [])) > 1e-9))
            ),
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

    def frozen_first(self):
        """The checksummed first snapshot is the source of grouping, order and XYZ."""
        first = self.meta["stages"][STAGES.index("first")]
        file = self.out / "first.npz"
        if not file.is_file() or sha(file) != first["sha256"]:
            raise ValueError("Missing or corrupt first checkpoint, recompute before first")
        with np.load(file, allow_pickle=False) as data:
            if not {"X", "observations", "ends", "banned", "core", "R", "C"} <= set(data):
                raise ValueError("Incomplete first checkpoint, recompute before first")
            self.check_identity(data, "first")
            xyz, cores = data["X"], _unpack_tracks(data)
            if (
                xyz.shape != (len(cores), 3)
                or not np.isfinite(xyz).all()
                or {o for t in cores for o in t} != self.core
                or not self.core.isdisjoint(self.banned)
            ):
                raise ValueError("Invalid core grouping or XYZ, recompute before first")
        return xyz, cores

    def check_identity(self, data, name):
        if (
            data.get("association_version") != ASSOCIATION_VERSION
            or data.get("association_stage") != name
            or not np.array_equal(data.get("view_ids"), self.s.ids)
            or not np.array_equal(data.get("core"), np.asarray(sorted(self.core)).reshape(-1, 2))
            or not np.array_equal(data.get("banned"), np.asarray(sorted(self.banned)).reshape(-1, 2))
        ):
            raise ValueError(
                "Invalid association version, mapping, core or banned IDs. Recompute from first or earlier"
            )
        if name != "first" and (
            data.get("first_sha256") != self.meta["stages"][STAGES.index("first")]["sha256"]
            or data.get("association_policy") != self.args.association_policy
        ):
            raise ValueError("Association provenance mismatch, recompute from first")
        if name == "complete":
            stats = self.meta["stages"][STAGES.index("complete")]["stats"]
            witnesses = np.asarray(
                [list(w["edge"]) + [w["right"]] for w in stats.get("merge_witnesses", [])]
            ).reshape(-1, 3, 2)
            if not np.array_equal(data.get("merge_witnesses"), witnesses):
                raise ValueError("Missing candidate provenance, recompute from first")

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
            "profile",
            "predictions_sha256",
            "manifest_sha256",
            "frontend",
            "pair_mode",
            "confidence",
            "score_scale",
            "camera_ids",
            "implementation",
        ):
            if old.get(k) != self.meta[k]:
                raise ValueError(
                    f"Checkpoint mismatch in {k}, recompute from a compatible first or earlier"
                )
        # Compare the executed prefix, never reject a fixed checkpoint solely
        # because a future loss has changed. A full snapshot includes that loss.
        for key, settings in self.meta["config"]["solver"].items():
            if STAGES.index(key) >= n:
                continue
            old_stage = old["stages"][STAGES.index(key)]
            if (
                old["config"].get("solver", {}).get(key) != settings
                or old_stage.get("effective", {}).get("solver") != settings
            ):
                raise ValueError(f"Solver mismatch at {key}, resume before {key}")
        for switch, stage in [
            ("no_ra", "ra"),
            ("no_gp", "gp"),
            ("direct_ba", "fixed"),
            ("no_completion", "complete"),
            ("association_policy", "complete"),
            ("no_refine", "refine"),
        ]:
            if STAGES.index(stage) < n and self.meta["config"][switch] != old["config"].get(switch):
                raise ValueError(f"Cannot change --{switch} after {stage}, resume earlier")
        for k in ("K", "A_feature", "A_depth", "radial", "ids"):
            if not np.array_equal(old[k], self.meta[k]):
                raise ValueError(f"Checkpoint calibration mismatch in {k}")
        for stage in old["stages"][:n]:
            file = src / stage["file"]
            expected = "matches_pose.npz" if stage["stage"] == "matches" else stage["stage"] + ".npz"
            if (
                file.name != expected
                or file.parent != src
                or not file.is_file()
                or sha(file) != stage["sha256"]
            ):
                raise ValueError(
                    f"Invalid checkpoint checksum for {stage['stage']}, recompute from first or earlier"
                )
            shutil.copyfile(file, self.out / file.name)
            stage["restored"] = True
            self.meta["stages"].append(stage)
        self.s.budget(self.s.base + file.stat().st_size * 24, "restore checkpoint")
        with np.load(file, allow_pickle=False) as data:
            if not {"R", "C", "X", "observations", "ends", "core", "banned"} <= set(data):
                raise ValueError("Incomplete checkpoint, recompute from first or earlier")
            self.R, self.C, self.X = data["R"], data["C"], data["X"]
            self.tracks = _unpack_tracks(data)
            self.banned, self.core = map(
                lambda k: set(map(tuple, data[k].tolist())), ("banned", "core")
            )
            if n > STAGES.index("first"):
                self.check_identity(data, end)
                frozen_xyz, frozen_tracks = self.frozen_first()
                if end in ("complete", "closure"):
                    with np.load(self.out / "first.npz", allow_pickle=False) as first:
                        if any(not np.array_equal(data[k], first[k]) for k in ("R", "C")):
                            raise ValueError("Candidate pose mismatch, recompute from first")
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
        if end == "complete":
            tr.validate_proposal(
                self.s,
                self.X,
                self.tracks,
                frozen_xyz,
                frozen_tracks,
                self.edges,
                self.banned,
                stage["stats"],
            )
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
            return dict(skip="ablation" if a.no_refine else "unchanged", triggers=reasons)
        old_r, old_c = self.R, self.C
        extra = self.s.limit - self.reserve - sum(map(len, self.tracks)) * 256
        self.R, self.C, self.X, stats = solver.solve(
            self.s,
            self.R,
            self.C,
            self.X,
            self.tracks,
            name,
            memory_mb=extra / 2**20,
            config=self.schedule,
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
        elif name == "final" and a.association_policy == "strict":
            _, cores = self.frozen_first()
            self.X, self.tracks, stats = tr.final_associations(
                s, self.R, self.C, self.X, self.tracks, self.edges, self.banned, cores
            )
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
            xyz, cores = self.frozen_first()
            proposal = self.meta["stages"][STAGES.index("complete")]["stats"]
            self.X, self.tracks, stats = tr.close_new(
                s,
                self.R,
                self.C,
                self.X,
                self.tracks,
                self.edges,
                self.banned,
                xyz,
                cores,
                proposal=proposal,
                policy=a.association_policy,
            )
        elif name == "relocation":
            from .relocation import relocate

            full = self.meta["stages"][STAGES.index("full")]["stats"]
            s.scale_observable = full["gauge"]["scale_observable"]
            self.R, self.C, self.X, self.tracks, stats = relocate(
                s, self.R, self.C, self.X, self.tracks, self.edges, self.banned
            )
            stats.update(full_gauge=full["gauge"], fixed_bodies=full["fixed_bodies"])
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
        None
        if args.no_gt
        else (Path(args.gt_model) if args.gt_model else Path(args.scene) / "sparse/1")
    )
    if gt and not args.gt_model and not (gt / "images.bin").is_file():
        gt = None
    with publish(args.output) as out:
        if args.report_only:
            if args.resume or args.dense or args.match_cache:
                raise ValueError("Report-only mode does not run the pipeline")
            report(args.report_only, out, gt, memory_mb=args.memory_mb)
            return
        start = time.perf_counter()
        runner = Reconstruction(args, out)
        first = runner.restore(args.resume) if args.resume else 0
        for name in STAGES[first : STAGES.index(args.stop_after) + 1]:
            begin = start if name == "prediction" else time.perf_counter()
            try:
                stats = runner.step(name)
                runner.record(name, stats, begin)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                if args.profile:
                    # publish() discards incomplete models. Keep diagnostics
                    # separately, without overwriting any earlier attempt.
                    dest = Path(args.output)
                    failure = dict(
                        status="failed",
                        stage=name,
                        error_type=type(exc).__name__,
                        error=str(exc),
                        config=runner.meta["config"],
                        effective=runner.stage_settings(name),
                        tracks=len(runner.tracks),
                        observations=sum(map(len, runner.tracks)),
                        completed=[s["stage"] for s in runner.meta["stages"]],
                        **resources(),
                    )
                    with tempfile.NamedTemporaryFile(
                        dir=dest.parent, prefix=dest.name + ".failed-", suffix=".json", delete=False
                    ) as log:
                        dump(log.name, failure)
                    print("Failed stage", name, "diagnostics", log.name, flush=True)
                raise
        if args.dense:
            if args.stop_after != "export":
                raise ValueError("Densification requires export")
            from .dense import densify

            runner.meta["dense"] = densify(runner.s, out, out / "dense")
        runner.meta.update(status="completed", seconds=time.perf_counter() - start, **resources())
        runner.meta["missing_stages"] = list(STAGES[len(runner.meta["stages"]) :])
        runner.meta["output_checksums"] = {p.name: sha(p) for p in out.glob("*.bin")}
        dump(out / "run.json", runner.meta)
        scores = report(out, out, gt, memory_mb=args.memory_mb)
        print(
            "Last stage",
            scores[-1]["stage"],
            "common",
            scores[-1]["common"],
            "Sim(3) ATE",
            scores[-1].get("sim3_ate", "not evaluated"),
        )
    print("Published", args.output)
