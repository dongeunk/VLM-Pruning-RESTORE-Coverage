# SPDX-License-Identifier: GPL-3.0-only
# Adapted from RESTORE (Cho, Baek, Kim and Ham), commit 38b9525.
# Local adaptation and packaging through 2026-12-27. See THIRD_PARTY_NOTICES.md.
"""Input checks and cosine similarity for supplied candidate features."""
import torch


def validate(x, k):
    if x.ndim != 2 or not x.is_floating_point() or not 1 <= k <= len(x):
        raise ValueError("Expected floating [N,D] and a budget in 1..N")
    norm = x.norm(dim=-1)
    if not (torch.isfinite(norm) & (norm > 0)).all():
        raise ValueError("Invalid feature norm")


def cosine(x):
    unit = x / x.norm(dim=-1, keepdim=True)
    return unit @ unit.T
