"""Deterministic episodes, horizon measurements, atomic resumable updates."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, save_checkpoint
from neurodev_galaxy2.twins import (
    _batch,
    _episodic_batch,
    batch_schedule,
    episodic_batch_schedule,
    module_sha256,
)
from torch.nn import functional as F

from .common import capture_rng, restore_rng, settings
from .runtime import PairCarrier


@torch.inference_mode()
def measure(model, panel, device):
    modes = {name: module.training for name, module in model.named_modules()}
    model.eval()
    try:
        tokens, labels, _ = panel.device_tensors(device)
        if panel.mechanism.episodic:
            tokens, labels = tokens.reshape(-1, 2, 8, 48), labels.reshape(-1, 2)
            first, state, _ = model(tokens[:, 0], {})
            second, _, _ = model(tokens[:, 1], state)
            logits = torch.stack((first, second), 1).flatten(0, 1)
            labels = labels.flatten()
        else:
            logits, _, _ = model(tokens, {})
        return {
            "accuracy": float((logits.argmax(-1) == labels).float().mean()),
            "loss": float(F.cross_entropy(logits, labels)),
            "examples": len(labels),
        }
    finally:
        for name, module in model.named_modules():
            module.training = modes[name]


def restore_model(path, device="cpu"):
    saved = load_checkpoint(Path(path), device=torch.device(device))
    model = PairCarrier.from_description(saved["description"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved


def fit(
    model,
    train,
    report,
    *,
    updates,
    seed,
    directory,
    device="cpu",
    cfg=None,
    horizons=(),
    outer_panels=None,
    pause_after=None,
):
    cfg = settings() if cfg is None else cfg
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    model.to(device)
    factory = episodic_batch_schedule if train.mechanism.episodic else batch_schedule
    schedule = factory(
        len(train), updates, cfg["batch_size"], derived_seed(seed, "batches")
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        foreach=False,
    )
    description = model.description()
    identity = {
        "description": description,
        "initial": module_sha256(model),
        "train": train.sha256,
        "report": report.sha256,
        "schedule": canonical_sha256(schedule),
        "updates": updates,
        "cfg": cfg,
        "device": str(device),
        "horizons": list(horizons),
        "outer": {k: p.sha256 for k, p in (outer_panels or {}).items()},
    }
    path = directory / "checkpoint.json"
    start, curve, results, writes, examples, elapsed = 0, [], {}, 0, 0, 0.0
    if path.exists():
        saved = load_checkpoint(path, device=device)
        if saved["identity"] != identity:
            raise ValueError("checkpoint identity changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        start, curve, results = saved["update"], saved["curve"], saved["horizons"]
        writes, examples, elapsed = saved["writes"], saved["examples"], saved["seconds"]
    else:
        curve = [{"update": 0, **measure(model, report, device)}]
    started = time.perf_counter()
    for update in range(start + 1, updates + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if train.mechanism.episodic:
            x1, y1, x2, y2 = _episodic_batch(train, schedule[update - 1], device)
            z1, state, w1 = model(x1, {})
            z2, _, w2 = model(x2, state)
            loss = (F.cross_entropy(z1, y1) + F.cross_entropy(z2, y2)) / 2
            observed_writes, count = w1 + w2, y1.numel() + y2.numel()
        else:
            x, y, _ = _batch(train, schedule[update - 1], device)
            logits, _, observed_writes = model(x, {})
            loss, count = F.cross_entropy(logits, y), y.numel()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(
                parameters, cfg["gradient_clip"], error_if_nonfinite=True, foreach=False
            )
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            raise FloatingPointError("nonfinite gradient") from error
        optimizer.step()
        if not all(torch.isfinite(p).all() for p in parameters):
            raise FloatingPointError("nonfinite parameter")
        writes, examples = writes + observed_writes, examples + int(count)
        if (
            update % cfg["curve_interval"] == 0
            or update in horizons
            or update == updates
        ):
            curve.append({"update": update, **measure(model, report, device)})
        if update in horizons:
            results[str(update)] = {
                "inner": measure(model, report, device),
                "outer": {
                    k: measure(model, p, device)
                    for k, p in (outer_panels or {}).items()
                },
                "model_sha256": module_sha256(model),
                "gates": {k: float(v.detach().tanh()) for k, v in model.gates.items()},
            }
        if (
            update % cfg["checkpoint_interval"] == 0
            or update == updates
            or update == pause_after
        ):
            snapshot = {
                "identity": identity,
                "description": description,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": capture_rng(),
                "update": update,
                "curve": curve,
                "horizons": results,
                "writes": writes,
                "examples": examples,
                "state": {},
                "episode_boundary": True,
                "seconds": elapsed + time.perf_counter() - started,
            }
            save_checkpoint(path, snapshot)
            if update in horizons:
                save_checkpoint(directory / f"horizon_{update}.json", snapshot)
        if pause_after is not None and update >= pause_after:
            return {"status": "PAUSED", "update": update}
    final_seconds = elapsed + time.perf_counter() - started
    if start == updates:
        final_seconds = elapsed
    return {
        "status": "COMPLETE",
        "updates": updates,
        "curve": curve,
        "horizons": results,
        "writes": writes,
        "examples": examples,
        "seconds": final_seconds,
        "checkpoint": str(path),
        "model_sha256": module_sha256(model),
    }
