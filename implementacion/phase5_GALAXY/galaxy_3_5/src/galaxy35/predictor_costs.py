"""Post-fit execution audit: report inactive parameters and actual inference latency."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from neurodev_galaxy2.durability import load_json

from .catalog import context_key, queries
from .common import put, resource_guard
from .models import CONFIGS, ablate, descriptors, graph_batch
from .service import ShadowService


def run(output):
    if (output / "predictor_costs.json").exists():
        return load_json(output / "predictor_costs.json")
    catalog = load_json(output / "catalog.json")
    q = queries(catalog)[0]
    block = next(b for b in catalog["blocks"] if b["id"] == q["block"])
    features = load_json(output / "features" / (context_key(q) + ".json"))["features"]
    pool = {"p_program": block["members"][0], "features": features}
    rows, spans = [], {}
    for i, row in enumerate(block["members"][1:]):
        values = []
        for name, value in descriptors(
            pool, {"program": row, "features": features["candidates"][i]}
        ).items():
            spans[name] = (len(values), len(values) + len(value))
            values += value
        rows.append(values)
    graphs = [
        (block["members"][0]["graph"], row["graph"]) for row in block["members"][1:]
    ]
    result = {
        "models": {},
        "batch_candidates": 4,
        "members_measured": 1,
        "ensemble_members": 3,
        "excludes_probes_and_host_to_device_transfer": True,
        "selection_outcomes_used": False,
    }
    for config in CONFIGS[3:]:
        member = ShadowService(output / "learning", config=config["name"]).members[0]
        x = ablate(np.asarray(rows, np.float32), spans, config)
        x = (x - member["center"]) / member["scale"]
        model = copy.deepcopy(member["model"])
        model.zero_grad(set_to_none=True)
        model(
            torch.tensor(x, dtype=torch.float32), graph_batch(graphs)
        ).sum().backward()
        total = sum(p.numel() for p in model.parameters())
        active = sum(p.numel() for p in model.parameters() if p.grad is not None)
        record = {
            "allocated_parameters": total,
            "parameters_in_executed_graph": active,
            "unused_parameters": total - active,
            "latency_seconds": {},
        }
        for device in ("cpu", "cuda"):
            if device == "cuda" and not torch.cuda.is_available():
                continue
            resource_guard(output, device=device)
            model = copy.deepcopy(member["model"]).to(device).eval()
            tx, graph = (
                torch.tensor(x, dtype=torch.float32, device=device),
                graph_batch(graphs, device),
            )
            with torch.inference_mode():
                for _ in range(5):
                    model(tx, graph)
                if device == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                for _ in range(30):
                    model(tx, graph)
                if device == "cuda":
                    torch.cuda.synchronize()
            record["latency_seconds"][device] = (time.perf_counter() - started) / 30
        result["models"][config["name"]] = record
    return put(output / "predictor_costs.json", result)
