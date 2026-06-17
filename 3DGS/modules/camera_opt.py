"""Camera Pose Optimization Module for 3DGS.
Ported from: CityGS (internal/renderers/gsplat_camera_opt.py)
Each camera gets a learnable 9D delta (3 trans + 6 rotation in 6D representation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Converts 6D rotation representation to 3x3 rotation matrix.
    Gram-Schmidt orthogonalization, from Zhou et al. CVPR 2019.
    """
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


class CameraOptModule(nn.Module):
    """Per-camera pose delta optimization via 9D embeddings.

    Each camera i has a 9D embedding:
      - First 3: translation delta dx (world units)
      - Last 6: rotation delta in 6D representation

    Forward: c2w' = c2w @ [rot(drot) | dx; 0 | 1]
    (right-multiply = local camera frame delta)
    """

    def __init__(self, n_cameras: int):
        super().__init__()
        self.embeds = nn.Embedding(n_cameras, 9)
        # Identity 6D rotation: [1,0,0, 0,1,0]
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def zero_init(self):
        nn.init.zeros_(self.embeds.weight)

    def forward(self, camtoworlds: torch.Tensor, cam_ids: torch.Tensor) -> torch.Tensor:
        """Apply learned delta to camera poses.

        Args:
            camtoworlds: (N, 4, 4) camera-to-world matrices
            cam_ids: (N,) camera indices

        Returns:
            adjusted camtoworlds: (N, 4, 4)
        """
        batch_shape = camtoworlds.shape[:-2]
        deltas = self.embeds(cam_ids)  # (N, 9)
        dx = deltas[..., :3]
        drot = deltas[..., 3:]
        rot = rotation_6d_to_matrix(drot + self.identity.expand(*batch_shape, -1))

        transform = torch.eye(4, device=deltas.device).repeat(*batch_shape, 1, 1)
        transform[..., :3, :3] = rot
        transform[..., :3, 3] = dx

        return torch.matmul(camtoworlds, transform)
