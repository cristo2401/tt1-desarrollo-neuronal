"""Small supervised pair evaluators; no organism updates, IDs or future labels."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

CONFIGS = (
    {"name": "additive", "kind": "additive"},
    {"name": "ridge", "kind": "ridge"},
    {"name": "tree", "kind": "tree"},
    {"name": "mlp", "kind": "mlp"},
    {"name": "message_passing", "kind": "graph"},
    {"name": "attention_0", "kind": "attention", "recycles": 0},
    {"name": "attention_1", "kind": "attention", "recycles": 1},
    {"name": "attention_3", "kind": "attention", "recycles": 3},
    {"name": "depth_control", "kind": "depth", "recycles": 3},
    {
        "name": "without_context",
        "kind": "attention",
        "recycles": 1,
        "ablation": "context",
    },
    {
        "name": "without_probes",
        "kind": "attention",
        "recycles": 1,
        "ablation": "probes",
    },
    {
        "name": "without_relations",
        "kind": "attention",
        "recycles": 1,
        "ablation": "relations",
    },
)


def descriptors(pool, candidate):
    """Whitelist: metadata, hash, task name, labels and adaptations never enter X."""
    features = pool["features"]
    return {
        "P_structure": pool["p_program"]["graph"]["summary"],
        "Q_structure": candidate["program"]["graph"]["summary"],
        "P_probe": features["P"],
        "Q_probe": candidate["features"]["Q"],
        "relation": candidate["features"]["relation"],
        "context": features["context"],
    }


def table(pools):
    rows, targets, graphs, keys, spans = [], [], [], [], {}
    for pool in pools:
        for candidate in pool["candidates"]:
            x = []
            for name, values in descriptors(pool, candidate).items():
                spans[name] = (len(x), len(x) + len(values))
                x += values
            rows.append(x)
            targets.append(
                [candidate.get(k) for k in ("solo_B", "interaction_B", "marginal_A")]
            )
            graphs.append((pool["p_program"]["graph"], candidate["program"]["graph"]))
            keys.append((pool["query"], candidate["index"]))
    return (
        np.asarray(rows, np.float32),
        np.asarray(targets, np.float32) * 100,
        graphs,
        keys,
        spans,
    )


def ablate(x, spans, config):
    x = x.copy()
    name = config.get("ablation")
    fields = {
        "context": ["context"],
        "probes": ["P_probe", "Q_probe", "relation"],
        "relations": ["relation"],
    }.get(name, [])
    if config["kind"] == "additive":
        fields += ["P_structure", "P_probe", "relation"]
    for field in fields:
        a, b = spans[field]
        x[:, a:b] = 0
    return x


def normalizer(train):
    center, scale = train.mean(0), train.std(0)
    return center, np.where(scale > 1e-6, scale, 1).astype(np.float32)


def graph_batch(graphs, device="cpu"):
    if not graphs:
        raise ValueError("empty graph batch")
    size = max(len(g["nodes"]) for pair in graphs for g in pair)
    width = len(graphs[0][0]["nodes"][0])
    nodes = torch.zeros(len(graphs), 2, size, width, device=device)
    mask = torch.zeros(len(graphs), 2, size, device=device)
    adjacency = torch.zeros(len(graphs), 2, 10, size, size, device=device)
    for i, pair in enumerate(graphs):
        for j, graph in enumerate(pair):
            n = len(graph["nodes"])
            nodes[i, j, :n] = torch.tensor(graph["nodes"], device=device)
            mask[i, j, :n] = 1
            for source, target, kind in graph["edges"]:
                if not (0 <= source < n and 0 <= target < n and 0 <= kind < 5):
                    raise ValueError("invalid typed edge")
                adjacency[i, j, kind, target, source] += 1
                adjacency[i, j, kind + 5, source, target] += 1
    adjacency /= adjacency.sum(-1, keepdim=True).clamp_min(1)
    return {"nodes": nodes, "mask": mask, "adjacency": adjacency}


class GraphEncoder(nn.Module):
    def __init__(self, node_width, dim=32):
        super().__init__()
        self.project = nn.Linear(node_width, dim)
        self.messages = nn.ModuleList(
            nn.Linear(dim, dim, bias=False) for _ in range(10)
        )
        self.update = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, graph, relations=True):
        h = torch.tanh(self.project(graph["nodes"]))
        for _ in range(2):
            message = torch.zeros_like(h)
            if relations:
                for kind, transform in enumerate(self.messages):
                    message = message + graph["adjacency"][:, :, kind] @ transform(h)
            h = self.norm(h + 0.2 * torch.tanh(self.update(h) + message))
        mask = graph["mask"].unsqueeze(-1)
        return (h * mask).sum(-2) / mask.sum(-2).clamp_min(1)


class Refine(nn.Module):
    def __init__(self, dim=32, *, attention=True):
        super().__init__()
        self.attention = (
            nn.MultiheadAttention(dim, 4, batch_first=True, dropout=0)
            if attention
            else None
        )
        self.mix = nn.Linear(3 * dim, 3 * dim) if not attention else None
        self.feed = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, tokens):
        update = (
            self.attention(tokens, tokens, tokens, need_weights=False)[0]
            if self.attention is not None
            else self.mix(tokens.flatten(1)).reshape_as(tokens)
        )
        tokens = self.norm1(tokens + 0.2 * torch.tanh(update))
        return self.norm2(tokens + 0.2 * torch.tanh(self.feed(tokens)))


class PairPredictor(nn.Module):
    def __init__(self, config, tab_width, node_width, dim=32):
        super().__init__()
        self.config = dict(config)
        self.tabular = nn.Sequential(
            nn.Linear(tab_width, 48), nn.GELU(), nn.Linear(48, dim)
        )
        kind = config["kind"]
        self.graph = None if kind == "mlp" else GraphEncoder(node_width, dim)
        self.roles = (
            nn.Parameter(torch.zeros(3, dim)) if self.graph is not None else None
        )
        self.initial = Refine(dim) if kind == "attention" else None
        self.refine = (
            Refine(dim, attention=kind != "depth")
            if kind in ("attention", "depth")
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(dim if kind == "mlp" else 3 * dim, 48),
            nn.GELU(),
            nn.Linear(48, 3),
        )
        if sum(p.numel() for p in self.parameters()) > 100_000:
            raise ValueError("neural member exceeds parameter budget")

    def forward(self, x, graph=None):
        context = self.tabular(x)
        if self.graph is None:
            return self.head(context)
        pair = self.graph(graph, relations=self.config.get("ablation") != "relations")
        tokens = torch.cat((pair, context.unsqueeze(1)), 1) + self.roles
        if self.initial is not None and self.config.get("ablation") != "relations":
            tokens = self.initial(tokens)
        for _ in range(self.config.get("recycles", 0)):
            if self.config.get("ablation") != "relations":
                tokens = self.refine(tokens)
        return self.head(tokens.flatten(1))


def objective(prediction, target):
    mask = torch.isfinite(target)
    safe = torch.nan_to_num(target)
    loss = nn.functional.smooth_l1_loss(prediction, safe, reduction="none")
    loss = (loss * mask).sum() / mask.sum().clamp_min(1)
    marginal_mask = mask[:, 0] & mask[:, 1]
    marginal = nn.functional.smooth_l1_loss(
        prediction[:, 0] + prediction[:, 1], safe[:, 0] + safe[:, 1], reduction="none"
    )
    return loss + (marginal * marginal_mask).sum() / marginal_mask.sum().clamp_min(1)
