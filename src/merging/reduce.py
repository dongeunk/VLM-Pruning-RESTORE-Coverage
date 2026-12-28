# SPDX-License-Identifier: GPL-3.0-only
# Adapted from RESTORE (Cho, Baek, Kim and Ham), commit 38b9525.
# Local adaptation and packaging through 2026-12-27. See THIRD_PARTY_NOTICES.md.
from dataclasses import dataclass
import torch
import torch.nn.functional as F

from src.anchors.select import Selection
from src.pruning.similarity import cosine, validate


@dataclass
class Pool:
    direct: torch.Tensor
    ids: torch.Tensor
    features: torch.Tensor
    raw: torch.Tensor


@dataclass
class Reduction:
    features: torch.Tensor
    sizes: torch.Tensor
    positions: torch.Tensor
    original: torch.Tensor
    source: torch.Tensor
    direct: torch.Tensor
    anchors: Selection | None
    first_order: torch.Tensor
    median_order: torch.Tensor


def partition(x, direct):
    if direct.ndim != 1 or direct.dtype != torch.long or direct.device != x.device:
        raise ValueError("Expected 1-D int64 retained IDs on the feature device")
    validate(x, len(direct))
    if direct.unique().numel() != len(direct) or direct.min() < 0 or direct.max() >= len(x):
        raise ValueError("Invalid retained IDs")
    keep = torch.ones(len(x), dtype=torch.bool, device=x.device)
    keep[direct] = False
    ids = keep.nonzero().flatten()
    features = x[ids]
    return Pool(direct, ids, features, cosine(features.float()))


def lower_median(source):
    counts = source.sum(1)
    rank = (counts - 1) // 2
    return (source.cumsum(1) > rank[:, None]).long().argmax(1)


def group_average(features, local, raw):
    # The anchors are destinations even when another token has identical features.
    labels = raw.index_select(1, local).argmax(1)
    labels[local] = torch.arange(len(local), device=features.device)
    members = F.one_hot(labels, len(local)).T.bool()
    remaining = torch.ones(len(features), device=features.device, dtype=torch.bool)
    remaining[local] = False
    # Preserve upstream [B,src,dst] strides and bmm accumulation order.
    mat = F.one_hot(labels[remaining],len(local)).to(features.dtype)[None].transpose(1,2)
    src = features[remaining][None]
    sums = features[local][None] + torch.bmm(mat,src)
    sizes = 1 + torch.bmm(mat,torch.ones_like(src[...,:1]))
    return (sums / sizes)[0], members


def merge(x, pool, anchors):
    means, members = group_average(pool.features.float(), anchors.local, pool.raw)
    direct = pool.direct
    source = torch.zeros(len(direct) + len(means), len(x), dtype=torch.bool, device=x.device)
    source[:len(direct)] = F.one_hot(direct, len(x)).bool()
    source[len(direct):, pool.ids] = members
    original = torch.cat([direct, anchors.original])
    values = torch.cat([x[direct], means.to(x.dtype)])
    # Both first-source sorts in the upstream wrapper are equivalent to this
    # global sort because distinct groups never share a first source.
    first = source.int().argmax(1).argsort(stable=True)
    median = lower_median(source[first])
    positions, final = median.sort()
    permutation = first[final]
    source = source[permutation]
    return Reduction(values[permutation], source.sum(1), positions, original[permutation],
                     source, direct, anchors, first, final)
