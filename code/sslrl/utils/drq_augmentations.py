"""Image augmentations shared by the Atari DrQ and RAD-Rainbow agents."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def random_shift(imgs: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Replication-pad a batch and independently crop each stacked state."""
    _, _, height, width = imgs.shape

    padded = F.pad(imgs.float(), (pad, pad, pad, pad), mode="replicate")
    crops = []
    for image in padded:
        y = np.random.randint(0, 2 * pad + 1)
        x = np.random.randint(0, 2 * pad + 1)
        crops.append(image[:, y:y + height, x:x + width].unsqueeze(0))

    return torch.cat(crops, 0)


def random_intensity(imgs: torch.Tensor, scale: float = 0.1) -> torch.Tensor:
    """Scale every stacked state by one clipped Gaussian intensity factor."""
    noise = torch.randn(
        (imgs.size(0), 1, 1, 1),
        device=imgs.device,
        dtype=imgs.dtype,
    )
    return imgs * (1.0 + scale * noise.clamp(-2.0, 2.0))
