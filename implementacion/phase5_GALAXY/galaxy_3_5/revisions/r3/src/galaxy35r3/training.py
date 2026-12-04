from __future__ import annotations

import time
import numpy as np
import torch
from galaxy35.common import initialize, resource_guard, capture_rng, restore_rng
from galaxy35r2.learning import FIELDS, subset
from neurodev_galaxy2.durability import load_json, load_checkpoint, save_checkpoint, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from .common import ART, EPOCHS, put, seed_everything
from .data import normalize
from .models import Predictor, decision_objective


def setup(device):
    if device == "cpu":
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    initialize()
    resource_guard(ART)
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free < 3.3 * 2**30:
            raise RuntimeError("GPU lacks 1 GiB allocator plus 2 GiB reserve")
        torch.cuda.set_per_process_memory_fraction(2**30 / total)


def dimensions(data):
    return {**{k: data[k].shape[-1] for k in FIELDS}, "nodes": data["graph"]["nodes"].shape[-1]}


def benchmark(dataset, device):
    setup(device)
    # Check the complete graph-residency cost, not only a tiny batch allocation.
    resident_graph = {k: v.to(device) for k, v in dataset["inputs"]["graph"].items()}
    raw = subset(dataset["inputs"], torch.arange(256))
    data = {k: {kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict) else v.to(device) for k, v in raw.items()}
    for name in ("functional_mask", "receiver_mask"):
        data[name] = data[name].bool()
    for name in FIELDS:
        data[name] = torch.sin(torch.arange(data[name].numel(), device=device).float()).reshape_as(data[name])
    data["maps"] = torch.sin(torch.arange(256 * 48 * 8, device=device).float()).reshape(256, 48, 2, 4)
    rows = []
    for name in ("D_ATTN", "G_CNN"):
        seed_everything(353016)
        model = Predictor(name, dimensions(data)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)
        target = torch.zeros(256, 2, device=device)
        utilities = torch.sin(torch.arange(64 * 12, device=device).float()).reshape(64, 12)
        times = []
        for step in range(23):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            decision_objective(model(data), target, utilities).backward()
            optimizer.step()
            if device == "cuda":
                torch.cuda.synchronize()
            if step >= 3:
                times.append(time.perf_counter() - start)
        rows.append({"name": name, "mean_step_seconds": float(np.mean(times)), "parameters": model.parameter_count})
        del model, optimizer
    return put(ART / f"benchmark_{device}.json", {"device": device, "records": rows,
               "resident_graph_bytes": sum(v.numel() * v.element_size() for v in resident_graph.values()),
               "peak_allocator_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
               "synthetic_targets": True, "quality_used": False, "scientific_fits": 0})


def fit(name, fold, seed, dataset, device, deadline, stopped):
    directory = ART / "fits" / f"{name}_fold{fold}_seed{seed}"
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        ledger_path = ART / "fit_ledger.json"
        ledger = load_json(ledger_path) if ledger_path.exists() else {"prior_fits": 261, "new_fit_limit": 45, "fits": {}}
        key = directory.name
        if key not in ledger["fits"]:
            if len(ledger["fits"]) >= 45:
                raise RuntimeError("fit budget exhausted")
            ledger["fits"][key] = {"status": "STARTED", "name": name, "fold": fold, "seed": seed}
            put(ledger_path, ledger)
        start = time.perf_counter()
        train = (dataset["folds"] != fold).numpy()
        held = torch.nonzero(dataset["folds"] == fold).flatten()
        data, scales = normalize(dataset, train, device)
        if device == "cuda" and torch.cuda.mem_get_info()[0] < 2 * 2**30:
            raise RuntimeError("GPU reserve reached; pause without changing backend")
        seed_everything(seed)
        model = Predictor(name, dimensions(data)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, foreach=False)
        identity = {"freeze": file_sha256(ART / "freeze.json"), "backend": device,
                    "name": name, "fold": fold, "seed": seed,
                    "spatial": file_sha256(ART / "spatial_freeze.json") if name.startswith("G_") else None}
        checkpoint = directory / "checkpoint.json"
        epoch_start, curve, prior_seconds = 0, [], 0.0
        if checkpoint.exists():
            saved = load_checkpoint(checkpoint, device=torch.device(device))
            if saved["identity"] != identity:
                raise ValueError("fit identity changed")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"])
            epoch_start, curve, prior_seconds = saved["epoch"], saved["curve"], saved["seconds"]
        target, utilities = dataset["targets"].to(device), dataset["utilities"].to(device)
        train_pools = torch.unique(dataset["pool_ids"][torch.tensor(train)])
        for epoch in range(epoch_start, EPOCHS):
            if stopped() or time.perf_counter() >= deadline:
                return {"status": "PAUSED_RESUMABLE", "name": key, "epoch": epoch}
            order = torch.randperm(len(train_pools), generator=torch.Generator().manual_seed(seed + epoch))
            losses = []
            model.train()
            for begin in range(0, len(order), 64):
                pools = train_pools[order[begin:begin + 64]].to(device)
                ix = (pools[:, None] * 4 + torch.arange(4, device=device)).flatten()
                optimizer.zero_grad(set_to_none=True)
                loss = decision_objective(model(subset(data, ix)), target[ix], utilities[pools])
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite decision loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            curve.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses))})
            save_checkpoint(checkpoint, {"identity": identity, "epoch": epoch + 1,
                            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "normalizers": scales, "rng": capture_rng(), "curve": curve,
                            "seconds": prior_seconds + time.perf_counter() - start})
        model.eval()
        outputs, permuted = [], []
        with torch.no_grad():
            for begin in range(0, len(held), 256):
                batch = subset(data, held[begin:begin + 256].to(device))
                outputs.append(model(batch).cpu())
                if name in ("G_MLP", "G_CNN"):
                    batch["maps"] = batch["maps"].flatten(2)[:, :, [7, 0, 4, 2, 5, 1, 6, 3]].reshape(-1, 48, 2, 4)
                    permuted.append(model(batch).cpu())
        prediction = torch.cat(outputs)
        if not torch.isfinite(prediction).all() or prediction.abs().max() > 100:
            raise FloatingPointError("invalid effect prediction")
        result = {"status": "COMPLETE", "name": name, "fold": fold, "seed": seed,
                  "source_indices": dataset["source_indices"][held].tolist(),
                  "predictions_pp": prediction.tolist(),
                  "permuted_predictions_pp": torch.cat(permuted).tolist() if permuted else None,
                  "seconds": prior_seconds + time.perf_counter() - start,
                  "parameters": model.parameter_count, "backend": device, "epochs": EPOCHS,
                  "training_pools": len(train_pools), "heldout_pools": len(held) // 4}
        put(directory / "result.json", result)
        ledger = load_json(ledger_path)
        ledger["fits"][key].update(status="COMPLETE", seconds=result["seconds"])
        put(ledger_path, ledger)
        return result
