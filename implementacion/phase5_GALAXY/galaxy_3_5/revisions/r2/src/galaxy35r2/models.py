"""Two channels and receiver-query cross attention. Never a program generator."""

from __future__ import annotations

import numpy as np
import torch
from galaxy35.models import graph_batch
from galaxy35r1n.numerics import normalizer
from torch import nn

CONFIGS = (
    {"name": "C0", "kind": "ridge", "resources_only": True},
    {"name": "C1", "kind": "mlp"},
    {"name": "C2", "kind": "pooled"},
    {"name": "C3", "kind": "messages"},
    {"name": "C4", "kind": "dual", "recycles": 0},
    {"name": "C5", "kind": "dual", "recycles": 1},
    {"name": "C6", "kind": "dual", "recycles": 3},
    {"name": "C7", "kind": "dual", "recycles": 3, "independent": True},
    {"name": "C8", "kind": "dual", "recycles": 3, "ablation": "pieces"},
    {"name": "C9", "kind": "dual", "recycles": 3, "ablation": "receiver"},
    {"name": "C10", "kind": "ridge"},
    {"name": "C11", "kind": "dual", "recycles": 3, "pretrain_epochs": 30},
)
INITIAL = ("C0", "C1", "C2", "C3", "C4", "C10")


def physical(pair):
    values = []
    for graph in pair:
        values += [
            np.log1p(v) for _, v in sorted(graph["costs"].items()) if type(v) is int
        ]
        values += [np.log1p(graph["physical_node_count"])]
    return values


def row_features(pair, observation):
    resources = physical(pair)
    functional, receiver = (
        np.asarray(observation["functional"]),
        np.asarray(observation["receiver"]),
    )
    fm, rm = (
        np.asarray(observation["functional_mask"]),
        np.asarray(observation["receiver_mask"]),
    )
    return {
        "resources": resources,
        "functional": functional * fm[:, None],
        "receiver": receiver * rm[:, None],
        "functional_mask": fm,
        "receiver_mask": rm,
        "gradients": observation["gradients"],
        "tabular": np.concatenate(
            [
                resources,
                *[g["summary"] for g in pair],
                (functional * fm[:, None]).flatten(),
                fm,
                (receiver * rm[:, None]).flatten(),
                rm,
                observation["gradients"],
            ]
        ).tolist(),
    }


def fit_normalizers(rows):
    """Only training rows supplied by the split owner; constants retain N1 semantics."""
    result = {}
    for name in ("resources", "gradients", "tabular"):
        result[name] = normalizer(np.asarray([r[name] for r in rows]))
    for name in ("functional", "receiver"):
        value = np.concatenate(
            [np.asarray(r[name])[np.asarray(r[name + "_mask"], bool)] for r in rows]
        )
        result[name] = normalizer(value)
    return result


def batch(rows, graphs, scales, device="cpu"):
    result = {"graph": graph_batch(graphs, device)}
    for name in ("resources", "gradients", "tabular", "functional", "receiver"):
        center, scale = scales[name]
        values = (np.asarray([r[name] for r in rows], np.float64) - center) / scale
        if not np.isfinite(values).all():
            raise ValueError("invalid normalized features")
        result[name] = torch.as_tensor(values, dtype=torch.float32, device=device)
    for name in ("functional", "receiver"):
        result[name + "_mask"] = torch.as_tensor(
            np.asarray([r[name + "_mask"] for r in rows]),
            dtype=torch.bool,
            device=device,
        )
        result[name] *= result[name + "_mask"].unsqueeze(-1)
    return result


class NodeEncoder(nn.Module):
    def __init__(self, node_width, dim):
        super().__init__()
        self.input = nn.Linear(node_width, dim)
        self.messages = nn.ModuleList(
            nn.Linear(dim, dim, bias=False) for _ in range(10)
        )
        self.update, self.norm = nn.Linear(dim, dim), nn.LayerNorm(dim)

    def forward(self, graph):
        h = torch.tanh(self.input(graph["nodes"]))
        for _ in range(2):
            message = sum(
                graph["adjacency"][:, :, kind] @ transform(h)
                for kind, transform in enumerate(self.messages)
            )
            h = self.norm(h + 0.2 * torch.tanh(self.update(h) + message))
        return h * graph["mask"].unsqueeze(-1)


class CrossRefine(nn.Module):
    def __init__(self, dim, *, attention=True):
        super().__init__()
        self.attention = (
            nn.MultiheadAttention(dim, 4, batch_first=True, dropout=0)
            if attention
            else None
        )
        self.message = None if attention else nn.Linear(2 * dim, dim)
        self.feed = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, query, keys, mask, correction_scale=0.2):
        # Zero correction is exactly identity, including bypassing LayerNorm.
        if correction_scale == 0:
            return query
        if self.attention is not None:
            update = self.attention(
                query, keys, keys, key_padding_mask=~mask, need_weights=False
            )[0]
        else:
            mean = (keys * mask.unsqueeze(-1)).sum(1) / mask.sum(
                1, keepdim=True
            ).clamp_min(1)
            update = self.message(
                torch.cat([query, mean.unsqueeze(1).expand_as(query)], -1)
            )
        query = self.norm1(query + correction_scale * torch.tanh(update))
        return self.norm2(query + correction_scale * torch.tanh(self.feed(query)))


class DualPredictor(nn.Module):
    def __init__(self, config, dimensions, dim=32):
        super().__init__()
        self.config = dict(config)
        self.mixes_last_call = 0
        if config["kind"] == "ridge":
            raise ValueError("ridge uses the analytical fitting backend")
        if config["kind"] == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(dimensions["tabular"], 48),
                nn.GELU(),
                nn.Linear(48, 32),
                nn.GELU(),
                nn.Linear(32, 2),
            )
        else:
            self.mlp = None
            self.graph = NodeEncoder(dimensions["nodes"], dim)
            self.roles = nn.Parameter(torch.zeros(2, dim))
            self.functional = (
                nn.Linear(dimensions["functional"], dim)
                if config.get("ablation") != "pieces"
                else None
            )
            self.receiver = (
                nn.Linear(dimensions["receiver"], dim)
                if config.get("ablation") != "receiver"
                else None
            )
            self.context = nn.Linear(
                dimensions["resources"] + dimensions["gradients"], dim
            )
            self.null_receiver = (
                nn.Parameter(torch.zeros(1, 1, dim))
                if config.get("ablation") == "receiver"
                else None
            )
            self.initial = CrossRefine(dim, attention=config["kind"] != "messages")
            self.refinements = nn.ModuleList(
                CrossRefine(dim)
                for _ in range(
                    config.get("recycles", 0)
                    if config.get("independent")
                    else min(1, config.get("recycles", 0))
                )
            )
            self.head = nn.Sequential(nn.Linear(dim, 48), nn.GELU(), nn.Linear(48, 2))
            self.auxiliary = (
                nn.Linear(dim, 8) if config.get("pretrain_epochs") else None
            )
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 100000:
            raise ValueError("member exceeds 100000 trainable parameters")

    def encode(self, data, correction_scale=0.2):
        h = self.graph(data["graph"]) + self.roles[None, :, None, :]
        gm = data["graph"]["mask"].bool()
        if self.config["kind"] == "pooled":
            h = (h * gm.unsqueeze(-1)).sum(2) / gm.sum(2, keepdim=True).clamp_min(1)
            gm = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        else:
            h, gm = h.flatten(1, 2), gm.flatten(1, 2)
        keys, mask = h, gm
        if self.config.get("ablation") != "pieces":
            keys = torch.cat([keys, torch.tanh(self.functional(data["functional"]))], 1)
            mask = torch.cat([mask, data["functional_mask"]], 1)
        context = self.context(torch.cat([data["resources"], data["gradients"]], -1))
        if self.config.get("ablation") == "receiver":
            query = self.null_receiver.expand(len(h), -1, -1) + context[:, None]
            qm = torch.ones(query.shape[:2], dtype=torch.bool, device=query.device)
        else:
            query = torch.tanh(self.receiver(data["receiver"])) + context[:, None]
            qm = data["receiver_mask"]
        query = self.initial(query, keys, mask, correction_scale)
        self.mixes_last_call = 1
        for i in range(self.config.get("recycles", 0)):
            layer = self.refinements[i if self.config.get("independent") else 0]
            query = layer(query, keys, mask, correction_scale)
            self.mixes_last_call += 1
        return (query * qm.unsqueeze(-1)).sum(1) / qm.sum(1, keepdim=True).clamp_min(1)

    def forward(self, data, correction_scale=0.2):
        if self.mlp is not None:
            return self.mlp(data["tabular"])
        return self.head(self.encode(data, correction_scale))

    def pretrain_prediction(self, data):
        # Structure-only: no receiver-dependent descriptors on the input side.
        if self.auxiliary is None:
            raise ValueError("auxiliary head absent in non-pretraining configurations")
        h = self.graph(data["graph"])
        mask = data["graph"]["mask"].unsqueeze(-1)
        return self.auxiliary((h * mask).sum(2) / mask.sum(2).clamp_min(1))


def objective(prediction, target, pool_ids):
    mask = torch.isfinite(target)
    loss = nn.functional.smooth_l1_loss(
        prediction, torch.nan_to_num(target), reduction="none"
    )
    regression = (loss * mask).sum() / mask.sum().clamp_min(1)
    ranks = []
    for pool in torch.unique(pool_ids):
        ix = torch.nonzero((pool_ids == pool) & mask[:, 0]).flatten()
        if len(ix) < 2:
            continue
        pairs = torch.triu_indices(len(ix), len(ix), 1, device=ix.device)
        left, right = ix[pairs[0]], ix[pairs[1]]
        difference = target[left, 0] - target[right, 0]
        valid = abs(difference) >= 0.5
        if valid.any():
            ranks.append(
                nn.functional.softplus(
                    -difference[valid].sign()
                    * (prediction[left[valid], 0] - prediction[right[valid], 0])
                ).mean()
            )
    return regression + 0.25 * (
        torch.stack(ranks).mean() if ranks else prediction.sum() * 0
    )
