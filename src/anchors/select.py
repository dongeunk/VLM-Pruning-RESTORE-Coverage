# SPDX-License-Identifier: GPL-3.0-only
# Adapted from RESTORE (Cho, Baek, Kim and Ham), commit 38b9525.
# Local adaptation and packaging through 2026-12-27. See THIRD_PARTY_NOTICES.md.
"""All selector IDs are local until mapped through the ordered complement."""
from dataclasses import dataclass
import torch

from src.pruning.coverage import greedy_coverage, softmax_coverage
from src.pruning.similarity import validate


@dataclass
class Selection:
    order: torch.Tensor
    local: torch.Tensor
    original: torch.Tensor
    score: torch.Tensor | None


def distinctive(raw, k, paper=False):
    density = raw.sum(-1)
    row, col = density[:, None], density[None, :]
    if paper:
        mask = col > row
        maximum = raw.masked_fill(~mask, -torch.inf).amax(-1)
        maximum = maximum.masked_fill(~mask.any(-1), 0)
    else:
        maximum = raw.masked_fill(~(col < row), -1.).max(-1).values
        maximum = maximum.masked_fill(maximum == -1., 0)
    score = density * (1 - maximum)
    return score.topk(k).indices, score


def select(method, features, ids, raw, k, forced=None):
    validate(features, k)
    n = len(features)
    if ids.shape != (n,) or ids.unique().numel() != n or raw.shape != (n, n):
        raise ValueError("Inconsistent candidate mapping")
    if raw.dtype != torch.float32 or not torch.isfinite(raw).all():
        raise ValueError("Expected finite FP32 cosine")
    score = None
    if forced is not None:
        order = forced
    elif method == "M4":
        order = greedy_coverage(softmax_coverage(raw, .2), k, 4096)
    elif method in ("M2", "M3"):
        order, score = distinctive(raw, k, paper=method == "M3")
    else:
        raise ValueError(method)
    if order.shape != (k,) or order.unique().numel() != k or order.min() < 0 or order.max() >= n:
        raise ValueError("Invalid anchor IDs")
    local = order.sort().values
    return Selection(order, local, ids[local], score)
