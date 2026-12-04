from __future__ import annotations

import numpy as np
import torch
from galaxy35r2.catalog import key
from galaxy35r2.learning import normalized_inputs, subset
from galaxy35r1n.numerics import normalizer
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from .common import ART, PRIOR, put
from .models import slate_utilities


def load_base():
    dataset = load_checkpoint(PRIOR / "learning/dataset.json", device=torch.device("cpu"))
    pools = load_json(PRIOR / "learning/pools.json")["pools"]
    if len(pools) != 1728 or dataset["rows"] != 6912:
        raise ValueError("unexpected R2 cohort")
    if [p["query"] for p in pools] != dataset["queries"]:
        raise ValueError("pool order mismatch")
    dataset["utilities"] = torch.tensor([slate_utilities(p) for p in pools], dtype=torch.float32)
    return dataset, pools


def select_domain(dataset, pools, spatial=False):
    selected = [i for i, p in enumerate(pools) if not spatial or p["query"]["layout"] == "GRID"]
    ix = (torch.tensor(selected)[:, None] * 4 + torch.arange(4)).flatten()
    result = {"inputs": subset(dataset["inputs"], ix), "targets": dataset["targets"][ix],
              "folds": dataset["folds"][ix], "utilities": dataset["utilities"][selected],
              "pool_ids": torch.arange(len(ix)) // 4, "source_indices": ix,
              "queries": [pools[i]["query"] for i in selected]}
    if spatial:
        rows, masks, sources = [], [], {}
        for i in selected:
            path = ART / "spatial" / (key(pools[i]["query"]) + ".json")
            record = load_json(path)
            if record["query"] != pools[i]["query"] or not record["parent_unchanged"]:
                raise ValueError("spatial identity mismatch")
            rows.extend(record["maps"])
            masks.extend([record["moment_mask"]] * 4)
            sources[str(path)] = file_sha256(path)
        result["maps"] = torch.tensor(rows, dtype=torch.float32)
        result["map_mask"] = torch.tensor(masks, dtype=torch.bool).repeat_interleave(12, dim=1)[:, :, None, None]
        if result["maps"].shape != (2304, 48, 2, 4):
            raise ValueError("incomplete spatial cohort")
        value = {"files": sources, "pools": len(selected), "rows": len(ix)}
        path = ART / "spatial_freeze.json"
        if path.exists() and load_json(path) != value:
            raise ValueError("spatial cache changed")
        if not path.exists():
            save_checkpoint(ART / "maps.json", {"maps": result["maps"], "mask": result["map_mask"]})
            put(path, value)
    return result, [pools[i] for i in selected]


def normalize(dataset, train, device):
    data, scales = normalized_inputs(dataset["inputs"], train, device)
    if "maps" in dataset:
        values = dataset["maps"].numpy().astype(np.float64)
        available = dataset["map_mask"].numpy()
        center, scale = np.zeros(48), np.ones(48)
        for channel in range(48):
            present = train & available[:, channel, 0, 0]
            if present.any():
                c, s = normalizer(values[present, channel].reshape(-1, 1))
                center[channel], scale[channel] = c[0], s[0]
        maps = (values - center[None, :, None, None]) / scale[None, :, None, None]
        maps *= available
        if not np.isfinite(maps).all():
            raise FloatingPointError("nonfinite normalized maps")
        data["maps"] = torch.tensor(maps, dtype=torch.float32, device=device)
        scales["maps"] = {"center": center.tolist(), "scale": scale.tolist()}
    return data, scales
