from __future__ import annotations

import itertools
import torch
from torch import nn
from galaxy35r2.models import DualPredictor

PAIRS = tuple(itertools.permutations(range(4), 2))


def slate_utilities(pool):
    """Training labels only. Inner selection is distinct from exterior reward."""
    from galaxy35.analysis import choose
    baseline = pool["P"]["outer"]["B"]["accuracy"]
    return [100 * (choose(pool, pair)["B"] - baseline) for pair in PAIRS]


def slate_probabilities(scores):
    if scores.ndim != 2 or scores.shape[1] != 4:
        raise ValueError("four candidate scores per pool required")
    first = torch.softmax(scores, -1)
    # Conditional distribution of the second candidate, without replacement.
    logits = scores[:, None, :].expand(-1, 4, -1)
    masked = logits.masked_fill(torch.eye(4, device=scores.device, dtype=torch.bool)[None], -torch.inf)
    second = torch.softmax(masked, -1)
    return torch.stack([first[:, a] * second[:, a, b] for a, b in PAIRS], -1)


def decision_objective(prediction, target, utilities):
    if prediction.shape != target.shape or prediction.shape[0] % 4:
        raise ValueError("aligned complete pools required")
    if utilities.shape != (prediction.shape[0] // 4, 12):
        raise ValueError("twelve ordered slate utilities required")
    if not torch.isfinite(utilities).all():
        raise ValueError("missing slate utility")
    probabilities = slate_probabilities(prediction[:, 0].reshape(-1, 4))
    regret = utilities.max(-1, keepdim=True).values - utilities
    expected = (probabilities * regret).sum(-1).mean()
    mask = torch.isfinite(target)
    regression = (nn.functional.smooth_l1_loss(prediction, torch.nan_to_num(target), reduction="none") * mask).sum() / mask.sum().clamp_min(1)
    return expected + 0.1 * regression


class SpatialEncoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.layers = nn.Sequential(nn.Flatten(), nn.Linear(384, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
        elif kind == "cnn":
            self.layers = nn.Sequential(nn.Conv2d(48, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 32, 3, padding=1), nn.GELU())
            self.project = nn.Sequential(nn.Linear(64, 32), nn.GELU())
        else:
            raise ValueError(kind)

    def forward(self, maps):
        if maps.shape[1:] != (48, 2, 4):
            raise ValueError("real GRID 2x4 maps required")
        value = self.layers(maps)
        if self.kind == "cnn":
            value = self.project(torch.cat([value.mean((-2, -1)), value.amax((-2, -1))], -1))
        return value


class Predictor(nn.Module):
    def __init__(self, name, dimensions):
        super().__init__()
        config = {"kind": "mlp"} if name == "D_MLP" else {"kind": "dual", "recycles": 0}
        self.base = DualPredictor(config, dimensions)
        self.spatial = None
        if name in ("G_MLP", "G_CNN"):
            self.spatial = SpatialEncoder("mlp" if name == "G_MLP" else "cnn")
            self.base.head = nn.Identity()
            self.head = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 2))
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 100000:
            raise ValueError("active parameter budget exceeded")

    def forward(self, data):
        if self.spatial is None:
            return self.base(data)
        return self.head(torch.cat([self.base.encode(data), self.spatial(data["maps"])], -1))
