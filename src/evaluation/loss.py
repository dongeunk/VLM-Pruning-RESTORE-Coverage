# SPDX-License-Identifier: GPL-3.0-only
# Adapted from RESTORE (Cho, Baek, Kim and Ham), commit 38b9525.
# Local adaptation and packaging through 2026-12-27. See THIRD_PARTY_NOTICES.md.
import torch
from torch.nn.functional import normalize

from src.pruning.coverage import coverage_objective, softmax_coverage
from src.pruning.similarity import cosine, validate


def jaccard(a, b):
    left, right = set(a.tolist()), set(b.tolist())
    return len(left & right) / len(left | right)


def information(x, y, source):
    x, y = x.float(), y.float()
    validate(x, 1)
    validate(y, 1)
    sizes = source.sum(1).float()
    if not (sizes > 0).all() or (source.sum(0) > 1).any():
        raise ValueError("Invalid partition")
    distance = 1 - normalize(x) @ normalize(y).T
    weighted = (distance / sizes).amin(1).amax()
    before = source.float() @ x.norm(dim=1) / sizes
    after = y.norm(dim=1)
    result = dict(hausdorff=float(weighted), size_mean=float(sizes.mean()),
                  size_std=float(sizes.std(unbiased=False)), maximum=int(sizes.max()),
                  singleton=float((sizes == 1).float().mean()),
                  norm_delta=float((after - before).mean()), norm_ratio=float((after / before).mean()),
                  reconstruction_mean=None, reconstruction_p95=None)
    if source.any(0).all():
        errors = distance[source.T]
        result.update(reconstruction_mean=float(errors.mean()),
                      reconstruction_p95=float(errors.quantile(.95)))
    return result


def diagnostics(x, result):
    stats = {"full": information(x, result.features, result.source)}
    if result.anchors is None:
        return stats
    candidates = torch.ones(len(x), dtype=torch.bool, device=x.device)
    candidates[result.direct] = False
    merged = candidates[result.original]
    stats["merge_only"] = information(x[candidates], result.features[merged],
                                      result.source[merged][:, candidates])
    local = result.anchors.local
    raw = cosine(x[candidates].float())
    pairwise = raw[local][:, local]
    upper = torch.ones_like(pairwise, dtype=torch.bool).triu(1)
    stats["coverage"] = float(coverage_objective(softmax_coverage(raw, .2), local))
    stats["pair_cosine"] = float(pairwise[upper].mean()) if len(local) > 1 else None
    return stats
