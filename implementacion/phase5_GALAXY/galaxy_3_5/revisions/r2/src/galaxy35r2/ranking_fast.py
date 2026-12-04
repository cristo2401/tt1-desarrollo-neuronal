"""Technical candidate: move discrete ranking-index construction off the GPU.

The floating-point regression, per-pool softplus means and ordered final mean
remain unchanged. This module is not enabled by importing it.
"""

import numpy as np
import torch
from torch import nn


def objective(prediction, target, pool_ids):
    mask = torch.isfinite(target)
    loss = nn.functional.smooth_l1_loss(
        prediction, torch.nan_to_num(target), reduction="none"
    )
    regression = (loss * mask).sum() / mask.sum().clamp_min(1)
    # Targets are fixed, non-differentiable accuracy margins in this experiment.
    if target.requires_grad or pool_ids.requires_grad:
        raise ValueError("ranking targets and pool IDs must not be differentiable")
    ys, groups = target.detach().cpu().numpy(), pool_ids.detach().cpu().numpy()
    lefts, rights, counts = [], [], []
    for pool in np.unique(groups):
        ix = np.flatnonzero((groups == pool) & np.isfinite(ys[:, 0]))
        if len(ix) < 2:
            continue
        a, b = np.triu_indices(len(ix), 1)
        left, right = ix[a], ix[b]
        valid = abs(ys[left, 0] - ys[right, 0]) >= 0.5
        if valid.any():
            lefts.extend(left[valid].tolist())
            rights.extend(right[valid].tolist())
            counts.append(int(valid.sum()))
    if not counts:
        return regression + 0.25 * prediction.sum() * 0
    left = torch.tensor(lefts, dtype=torch.long, device=prediction.device)
    right = torch.tensor(rights, dtype=torch.long, device=prediction.device)
    ranks, start = [], 0
    for count in counts:
        l, r = left[start : start + count], right[start : start + count]
        difference = target[l, 0] - target[r, 0]
        ranks.append(
            nn.functional.softplus(
                -difference.sign() * (prediction[l, 0] - prediction[r, 0])
            ).mean()
        )
        start += count
    return regression + 0.25 * torch.stack(ranks).mean()
