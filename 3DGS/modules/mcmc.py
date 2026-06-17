"""MCMC Strategy for 3D Gaussian Splatting.
Adapted from: https://github.com/nerfstudio-project/gsplat and CityGS.
Paper: 3D Gaussian Splatting as Markov Chain Monte Carlo (https://arxiv.org/abs/2404.09591)
"""
import math
import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Union, Optional


@torch.no_grad()
def _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers, names=None):
    if names is None:
        names = list(params.keys())
    for name in names:
        param = params[name]
        new_param = param_fn(name, param)
        params[name] = new_param
        if name not in optimizers:
            continue
        optimizer = optimizers[name]
        for pg in optimizer.param_groups:
            param_state = optimizer.state[param]
            del optimizer.state[param]
            for key in list(param_state.keys()):
                if key != "step":
                    param_state[key] = optimizer_fn(key, param_state[key])
            pg["params"] = [new_param]
            optimizer.state[new_param] = param_state


def _multinomial_sample(weights: Tensor, n: int, replacement: bool = True) -> Tensor:
    import numpy as np
    num_elements = weights.size(0)
    if num_elements <= 2**24:
        return torch.multinomial(weights, n, replacement=replacement)
    weights_np = (weights / weights.sum()).cpu().numpy()
    idxs = np.random.choice(num_elements, size=n, p=weights_np, replace=replacement)
    return torch.from_numpy(idxs).to(weights.device)


def compute_relocation(opacities, scales, ratios, binoms):
    """Compute new opacities and scales for relocated/added Gaussians.
    Based on MCMC relocation algorithm.
    """
    eps = torch.finfo(torch.float32).eps
    K = (ratios + 1).clamp(max=binoms.shape[0] - 1).long()
    N = binoms[K, 1].float()  # binom(K, 1) = K

    # Eq. (9): compute new opacity
    new_opacities = 1 - (1 - opacities) ** (1 / K.float())
    new_opacities = new_opacities.clamp(min=0.005, max=1.0 - eps)

    # Scale adjustment
    new_scales = scales.clone()
    return new_opacities, new_scales


class MCMCController:
    """Standalone MCMC density controller for 3DGS."""

    def __init__(
        self,
        cap_max: int = 1_000_000,
        noise_lr: float = 5e5,
        refine_start_iter: int = 500,
        refine_stop_iter: int = 25_000,
        refine_every: int = 100,
        min_opacity: float = 0.005,
        verbose: bool = False,
    ):
        self.cap_max = cap_max
        self.noise_lr = noise_lr
        self.refine_start_iter = refine_start_iter
        self.refine_stop_iter = refine_stop_iter
        self.refine_every = refine_every
        self.min_opacity = min_opacity
        self.verbose = verbose

        # Precompute binomial coefficients
        n_max = 51
        binoms = torch.zeros((n_max, n_max))
        for n in range(n_max):
            for k in range(n + 1):
                binoms[n, k] = math.comb(n, k)
        self.binoms = binoms

        self.state: Dict[str, Tensor] = {}

    @staticmethod
    def _op_sigmoid(x, k=100, x0=0.995):
        return 1 / (1 + torch.exp(-k * (x - x0)))

    @staticmethod
    def _compute_cov3d(scales, quats):
        from diff_gaussian_rasterization import GaussianRasterizationSettings
        # Compute 3D covariance matrices
        scale_mat = torch.diag_embed(scales)
        # Normalize quaternions
        quats = F.normalize(quats, dim=-1)
        r, x, y, z = quats[..., 0], quats[..., 1], quats[..., 2], quats[..., 3]
        R = torch.stack([
            torch.stack([1-2*(y*y+z*z), 2*(x*y-r*z), 2*(x*z+r*y)], dim=-1),
            torch.stack([2*(x*y+r*z), 1-2*(x*x+z*z), 2*(y*z-r*x)], dim=-1),
            torch.stack([2*(x*z-r*y), 2*(y*z+r*x), 1-2*(x*x+y*y)], dim=-1),
        ], dim=-2)
        return R @ scale_mat @ scale_mat.transpose(-2, -1) @ R.transpose(-2, -1)

    def step_post_backward(self, params, optimizers, step: int, lr: float):
        """Called after loss.backward() and optimizer.step()."""
        self.binoms = self.binoms.to(params["means"].device)

        # Relocate + add new Gaussians periodically
        if (step > self.refine_start_iter and step < self.refine_stop_iter
                and step % self.refine_every == 0):
            self._relocate_gs(params, optimizers)
            self._add_new_gs(params, optimizers)
            torch.cuda.empty_cache()

        # Inject noise to positions (every step)
        self._inject_noise(params, lr)

    def _relocate_gs(self, params, optimizers):
        opacities = torch.sigmoid(params["opacities"].flatten())
        dead_mask = opacities <= self.min_opacity
        n_dead = dead_mask.sum().item()
        if n_dead == 0:
            return

        alive_mask = ~dead_mask
        dead_idx = dead_mask.nonzero(as_tuple=True)[0]
        alive_idx = alive_mask.nonzero(as_tuple=True)[0]

        # Sample from alive Gaussians based on opacity
        probs = opacities[alive_idx]
        sampled_idx = _multinomial_sample(probs, n_dead, replacement=True)
        sampled_idx = alive_idx[sampled_idx]
        ratio = torch.bincount(sampled_idx, minlength=len(params["means"])).unsqueeze(-1)

        new_opacities, new_scales = compute_relocation(
            opacities=opacities[sampled_idx],
            scales=torch.exp(params["scales"])[sampled_idx],
            ratios=ratio[sampled_idx] + 1,
            binoms=self.binoms,
        )

        def param_fn(name, p):
            if name == "opacities":
                p[sampled_idx] = torch.logit(new_opacities)
            elif name == "scales":
                p[sampled_idx] = torch.log(new_scales)
            p[dead_idx] = p[sampled_idx]
            return torch.nn.Parameter(p, requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            v[sampled_idx] = 0
            return v

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)

        if self.verbose:
            print(f"  MCMC: relocated {n_dead} Gaussians")

    def _add_new_gs(self, params, optimizers):
        current_n = len(params["means"])
        n_target = min(self.cap_max, int(1.05 * current_n))
        n_new = max(0, n_target - current_n)
        if n_new == 0:
            return

        opacities = torch.sigmoid(params["opacities"].flatten())
        sampled_idx = _multinomial_sample(opacities, n_new, replacement=True)
        ratio = torch.bincount(sampled_idx, minlength=len(params["means"])).unsqueeze(-1)

        new_opacities, new_scales = compute_relocation(
            opacities=opacities[sampled_idx],
            scales=torch.exp(params["scales"])[sampled_idx],
            ratios=ratio[sampled_idx] + 1,
            binoms=self.binoms,
        )

        def param_fn(name, p):
            if name == "opacities":
                p[sampled_idx] = torch.logit(new_opacities)
            elif name == "scales":
                p[sampled_idx] = torch.log(new_scales)
            p_new = torch.cat([p, p[sampled_idx]])
            return torch.nn.Parameter(p_new, requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            v_new = torch.zeros((n_new, *v.shape[1:]), device=v.device)
            return torch.cat([v, v_new])

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)

        if self.verbose:
            print(f"  MCMC: added {n_new} Gaussians (total={len(params['means'])})")

    def _inject_noise(self, params, lr: float):
        opacities = torch.sigmoid(params["opacities"].flatten())
        scales = torch.exp(params["scales"])
        cov3d = self._compute_cov3d(scales, params["quats"])

        noise_scale = self._op_sigmoid(1 - opacities) * self.noise_lr * lr
        noise = torch.randn_like(params["means"]) * noise_scale.unsqueeze(-1)
        noise = torch.bmm(cov3d, noise.unsqueeze(-1)).squeeze(-1)
        params["means"].add_(noise)
