"""Log-depth control fields for frozen, undistorted cameras."""

import time

import torch
import torch.nn.functional as F


def _resize(images, hw):
    return F.interpolate(
        images[:, None], size=hw, mode="bilinear", align_corners=False
    )[:, 0]


def _indices(hw, rows, u, v):
    """Bilinear interpolation with border replication on an integer-center grid."""
    h, w = hw
    x, y = u.clamp(0, w - 1), v.clamp(0, h - 1)
    ix, iy = x.long(), y.long()
    left = (rows * h + iy) * w + ix
    right = left + (ix < w - 1).long()
    down = (iy < h - 1).long() * w
    return left, right, left + down, right + down, x - ix, y - iy


def _sample(images, indices):
    tl, tr, bl, br, dx, dy = indices
    z = images.reshape(-1)
    return torch.lerp(torch.lerp(z[tl], z[tr], dx), torch.lerp(z[bl], z[br], dx), dy)


def _smooth_l1(r, beta):
    a = r.abs()
    return torch.where(a < beta, r.square() / (2 * beta), a - 0.5 * beta)


def _interpolator(n, grid, like):
    # Interpolating the basis once avoids scattering gradients from each pixel.
    basis = torch.eye(grid, device=like.device, dtype=like.dtype)[None]
    return F.interpolate(basis, size=n, mode="linear", align_corners=False)[
        0
    ].T.contiguous()


class _Problem:
    """One fixed camera-Z prediction and one correction field per registered row."""

    def __init__(self, data, grid, joint, device, dtype=torch.float32):
        def tensor(key):
            return torch.as_tensor(data[key], dtype=dtype, device=device)

        self.valid = tensor("valid")
        # An explicit base is already in the sparse model's units.
        z0 = (
            tensor("base_z")
            if "base_z" in data
            else tensor("raw") * tensor("scales")[:, None, None]
        )
        self.z = torch.where(self.valid.bool(), z0, 0.0)
        self.conf = tensor("conf")
        if (
            not torch.isfinite(self.z).all()
            or (self.z[self.valid.bool()] <= 0).any()
            or not torch.isfinite(self.conf[self.valid.bool()]).all()
        ):
            raise ValueError("Invalid depth or confidence in valid domain")
        self.conf = self.conf.nan_to_num(nan=0.0).clamp(0.05, 1)
        n, h, w = self.z.shape
        self.hw = h, w
        anchors = tensor("anchors")
        if anchors.ndim != 2 or anchors.shape[1] != 6 or not len(anchors):
            raise ValueError("Depth refinement requires weighted SfM anchors")
        row, x, y, z, weight, _ = anchors.T
        if (
            not torch.isfinite(anchors[:, :5]).all()
            or (weight < 0).any()
            or not torch.isfinite(weight.sum())
            or weight.sum() <= 0
            or (z <= 0).any()
            or ((row < 0) | (row >= n) | (row != row.long())).any()
            or ((x < 0) | (x > w - 1) | (y < 0) | (y > h - 1)).any()
        ):
            raise ValueError("Invalid SfM anchor coordinates, depth or weights")
        # Fixed anchors interpolate the original Z and log correction separately.
        native = _indices(self.hw, row.long(), x, y)
        if (_sample(self.valid, native) <= 0.999).any():
            raise ValueError("SfM anchor lacks valid depth support")
        self.base = _sample(self.z, native).log() - z.log()
        self.anchor_weight = weight / weight.sum()
        size = grid, grid
        self.anchor_grid = _indices(
            size, row.long(), (x + 0.5) / w * grid - 0.5, (y + 0.5) / h * grid - 0.5
        )
        self.prior_weight = _resize(self.conf, size)
        ref = _resize(self.z.clamp_min(1e-4), size).log()
        self.smooth_weight = [
            (-ref.diff(dim=k).abs() / 0.08).exp().clamp_min(0.01) for k in (1, 2)
        ]
        self.kept = []
        if joint:
            self.ly, self.lx = [_interpolator(k, grid, ref) for k in self.hw]
            edges = torch.as_tensor(data.get("edges", []), device=device)
            if (
                edges.ndim != 2
                or edges.shape[1] != 2
                or not len(edges)
                or ((edges < 0) | (edges >= n) | (edges != edges.long())).any()
            ):
                raise ValueError("Joint refinement requires valid neighbor edges")
            self._freeze_pairs(edges.long(), tensor("K"), tensor("R"), tensor("C"))

    def _freeze_pairs(self, edges, K, R, C):
        """Freeze eligibility and confidence at the initial depth across all edges."""
        if not all(torch.isfinite(a).all() for a in (K, R, C)):
            raise ValueError("Non-finite calibration or pose")
        i, j = edges.T
        # Row-vector rays. R is world to camera, C is the world optical center.
        axis = torch.arange(64, device=K.device, dtype=K.dtype) + 0.5
        y, x = torch.meshgrid(*(axis * (k / 64) - 0.5 for k in self.hw), indexing="ij")
        uv = torch.stack((x, y, torch.ones_like(x)), 2).reshape(-1, 3)
        rays = (uv @ torch.linalg.inv(K).transpose(1, 2))[i]
        self.direction = (rays @ (R[i] @ R[j].transpose(1, 2))).reshape(-1, 3)
        offset = (R[j] @ (C[i] - C[j])[:, :, None]).squeeze(-1)
        self.offset = offset[:, None, :].expand_as(rays).reshape(-1, 3)
        self.source = (
            i[:, None] * len(uv) + torch.arange(len(uv), device=i.device)
        ).flatten()
        self.target = j[:, None].expand(-1, len(uv)).flatten()
        self.fx, self.fy, self.cx, self.cy = [
            K[self.target, row, col] for row, col in [(0, 0), (1, 1), (0, 2), (1, 2)]
        ]
        u, v, z, radius = self._project(self.z)
        dest = _indices(self.hw, self.target, u, v)
        zj = _sample(self.z, dest)
        good = (_resize(self.valid, (64, 64)).flatten()[self.source] > 0.999) & (
            _sample(self.valid, dest) > 0.999
        )
        good &= (z > 1e-4) & (zj > 1e-4) & (radius < 0.99)
        good &= (z.clamp_min(1e-5).log() - zj.clamp_min(1e-5).log()).abs() < 0.2
        weight = torch.minimum(
            _resize(self.conf, (64, 64)).flatten()[self.source],
            _sample(self.conf, dest),
        )[good]
        if not len(weight) or not torch.isfinite(weight).all() or weight.sum() <= 0:
            raise ValueError("No positive-weight multi-view correspondences")
        self.kept = good.reshape(-1, len(uv)).sum(1).tolist()
        for key in ("source", "target", "direction", "offset", "fx", "fy", "cx", "cy"):
            setattr(self, key, getattr(self, key)[good])
        self.pair_weight = weight / weight.sum()

    def _project(self, depth):
        src = _resize(depth, (64, 64)).flatten()
        p = src[self.source, None] * self.direction + self.offset
        z = p[:, 2]
        den = z.clamp_min(1e-5)
        u = self.fx * (p[:, 0] / den) + self.cx
        v = self.fy * (p[:, 1] / den) + self.cy
        h, w = self.hw
        radius = torch.maximum(
            ((u + 0.5) * (2 / w) - 1).abs(), ((v + 0.5) * (2 / h) - 1).abs()
        )
        return u, v, z, radius

    def pair(self, field):
        # Project and sample *corrected native depths*. Gradients flow through
        # both views, including the movement of the projected target pixel.
        depth = self.z * torch.exp((self.ly @ field) @ self.lx.T)
        u, v, z, radius = self._project(depth)
        idx = _indices(self.hw, self.target, u, v)
        h, w = self.hw
        with torch.no_grad():
            good = (
                (u >= 0)
                & (u <= w - 1)
                & (v >= 0)
                & (v <= h - 1)
                & (_sample(self.valid, idx) > 0.999)
            )
        res = z.clamp_min(1e-5).log() - _sample(depth, idx).clamp_min(1e-5).log()
        weight = self.pair_weight
        return (
            (weight * good * _smooth_l1(res, 0.03)).sum(),
            (weight * F.relu(radius - 0.99)).sum(),
            (good * weight).sum(),
        )

    def local(self, field):
        prior = (self.prior_weight * field.square()).mean()
        smooth = field.new_zeros(())
        if field.shape[-1] > 1:
            for k, weight in enumerate(self.smooth_weight, 1):
                smooth = smooth + (weight * field.diff(dim=k).square()).mean()
        anchor = (
            self.anchor_weight
            * _smooth_l1(self.base + _sample(field, self.anchor_grid), 0.05)
        ).sum()
        return anchor, prior, smooth


def refine(data, grid, joint, steps, device):
    """Return float32 log multipliers [N, grid, grid] and JSON-compatible diagnostics.

    Apply the field to base_z (default raw * scales) after bilinear resize with
    align_corners=False.
    Input anchors are [row, u, v, camera Z, weight, point ID] in depth-grid pixels.
    """
    if grid not in (1, 16, 32) or steps < 1:
        raise ValueError("Expected a 1, 16 or 32 grid and positive iteration count")
    start = time.perf_counter()
    problem = _Problem(data, grid, joint, device)
    field = torch.nn.Parameter(torch.zeros_like(problem.prior_weight))
    optimizer = torch.optim.Adam([field], lr=0.025)
    trace = []
    for k in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        anchor, prior, smooth = problem.local(field)
        if joint:
            mv, escape, mass = problem.pair(field)
        else:
            mv = escape = mass = field.new_zeros(())
        loss = 0.25 * anchor + prior + 5 * smooth + mv + 0.3 * escape
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite depth loss at step {k}")
        if k in (0, 60, 120, 240, steps):
            x = field.detach()
            trace.append(
                dict(
                    step=k,
                    loss=loss.item(),
                    anchor=anchor.item(),
                    mv=mv.item(),
                    escape=escape.item(),
                    prior=prior.item(),
                    smooth=smooth.item(),
                    mass=mass.item(),
                    max_abs_control=x.abs().max().item(),
                    mean_control=x.mean().item(),
                    mean_local_std=x.std((1, 2), unbiased=False).mean().item(),
                    bound_fraction=(x.abs() >= 0.499999).float().mean().item(),
                )
            )
        if k == steps:
            break
        loss.backward()
        if not torch.isfinite(field.grad).all():
            raise FloatingPointError(f"Non-finite depth gradient at step {k}")
        optimizer.step()
        with torch.no_grad():
            field.clamp_(-0.5, 0.5)
    return field.detach().cpu().numpy(), dict(
        grid=grid,
        joint=joint,
        steps=steps,
        support_per_edge=problem.kept,
        pair_samples=sum(problem.kept),
        anchors=len(problem.base),
        trace=trace,
        seconds=time.perf_counter() - start,
    )
