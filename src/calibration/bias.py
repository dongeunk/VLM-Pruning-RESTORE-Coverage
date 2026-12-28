# SPDX-License-Identifier: GPL-3.0-only
# Adapted from RESTORE (Cho, Baek, Kim and Ham), commit 38b9525.
# Local adaptation and packaging through 2026-12-27. See THIRD_PARTY_NOTICES.md.
import torch


def layout(length, start, reduction, calibrated):
    n = len(reduction.sizes)
    device = reduction.sizes.device
    slots = torch.arange(length, device=device)
    keep = torch.cat((slots[:start], slots[start:start+n], slots[start+576:]))
    positions = torch.arange(len(keep), device=device)
    sizes = torch.ones(len(keep), device=device)
    if calibrated:
        positions[start:start+n] = start + reduction.positions
        positions[start+n:] += 576 - n
        sizes[start:start+n] = reduction.sizes
    uniform = sizes.clone()
    uniform[start:start+n] = 576 / n
    return keep, positions, uniform, sizes


def additive(positions, sizes, inv_freq, dtype, prefill, use_size=True, use_distance=True):
    bias = sizes.float().log() if use_size else torch.zeros_like(sizes, dtype=torch.float32)
    if not prefill:
        return bias.to(dtype)[None, None, None, :]
    length = len(positions)
    bias = bias.expand(length, length)
    if use_distance:
        distances = (positions[:, None] - positions).abs()
        table = torch.arange(int(positions.max()) + 1, device=positions.device).float()
        decay = torch.outer(table, inv_freq.float()).cos().mean(-1)
        bias = bias + (2 - decay[distances]).log()
    future = torch.ones_like(bias, dtype=torch.bool).triu(1)
    return bias.masked_fill(future, -torch.inf).to(dtype)[None, None]
