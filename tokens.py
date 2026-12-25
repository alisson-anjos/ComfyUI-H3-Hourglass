"""How native MiniMax-H3 tokens are grouped into 2 x 2 cells, and which cells stay native."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class Groups:
    """Tokens of one generated video: one ``(tokens, parts)`` tensor of native row indices per token size."""

    index: list[Tensor]

    def positions(self, native: Tensor) -> Tensor:
        """Rotary positions ``(rows, 3)`` of the native rows -> one per token: the mean of the positions it covers."""
        return torch.cat([native[i.to(native.device)].mean(1) for i in self.index])


def merged_groups(steps: int, height: int, width: int) -> Groups:
    """Every 2 x 2 cell of a video of ``steps`` latent steps and ``height`` x ``width`` latent pixels as one token."""
    rows, cols = height // 2, width // 2
    if rows % 2 or cols % 2:
        raise ValueError(f"Token Hourglass needs a width and height that are multiples of 64 px (this one is {width * 16} x {height * 16}).")
    r = torch.arange(rows).reshape(rows // 2, 2, 1, 1)
    c = torch.arange(cols).reshape(1, 1, cols // 2, 2)
    cells = (r * cols + c).permute(0, 2, 1, 3).reshape(-1, 4)
    offsets = (torch.arange(steps) * rows * cols)[:, None, None]
    return Groups([(offsets + cells[None]).reshape(-1, 4)])


def split_cells(groups: Groups, chosen: Tensor) -> Groups:
    """The ``chosen`` cells go back to native tokens, the other ones stay merged."""
    index = groups.index[0]
    if not bool(chosen.any()):
        return groups
    parts = [index[chosen].reshape(-1, 1)]
    if not bool(chosen.all()):
        parts.append(index[~chosen])
    return Groups(parts)


def top_cells(score: Tensor, percent: float) -> Tensor:
    """Mask of the ``percent`` cells with the highest score."""
    chosen = torch.zeros(score.numel(), dtype=torch.bool)
    count = round(score.numel() * percent / 100.0)
    if count > 0:
        chosen[score.reshape(-1).topk(count).indices.cpu()] = True
    return chosen


def detail_score(x0: Tensor) -> Tensor:
    """Clean estimate ``(1, C, T, H, W)`` -> how much each cell varies, ``(T, H/4, W/4)``."""
    x = x0[0].float()
    x = x / x.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    mean = F.avg_pool2d(x.transpose(0, 1), 4)
    score = (F.avg_pool2d(x.transpose(0, 1).square(), 4) - mean.square()).clamp(min=0).mean(1)
    # an edge that moves reaches the neighbouring cells and latent steps
    near = F.max_pool3d(score[None, None], 3, stride=1, padding=1)[0, 0]
    return score + 0.5 * near


class DetailMap:
    """Keeps the clean estimate of the last step, to find the busy cells of the next one."""

    def __init__(self, percent: float) -> None:
        self.percent = float(percent)
        self.x0: Tensor | None = None
        self.sigma = 0.0

    def current(self, shape: tuple[int, ...], sigma: float) -> Tensor | None:
        if self.x0 is not None and (sigma > self.sigma + 1e-6 or tuple(self.x0.shape) != tuple(shape)):
            self.x0 = None  # a new run
        return self.x0

    def remember(self, x: Tensor, velocity: Tensor, sigma: float) -> None:
        self.x0, self.sigma = (x.float() - sigma * velocity.float()).detach(), sigma
