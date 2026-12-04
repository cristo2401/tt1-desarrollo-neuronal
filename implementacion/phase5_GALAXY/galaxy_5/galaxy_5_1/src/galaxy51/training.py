"""Bounded replay, independent episode units and exact segment resume."""

import time, os
from pathlib import Path
import torch
from torch.nn import functional as F
from galaxy35.training import measure
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from .common import seed, digest, settings, capture_rng, restore_rng
from galaxy50.runtime import fingerprint, task_context


def session_guard():
    if time.time() > float(os.getenv("GALAXY51_DEADLINE", "inf")):
        raise RuntimeError("session deadline reached; checkpoints are resumable")
    from galaxy35.common import resource_guard
    from .common import ART

    if (ART / "STOP_RESOURCE.json").exists():
        raise RuntimeError("resource stop recorded; checkpoints are resumable")
    if ART.exists():
        resource_guard(ART)


def measure_task(m, task, panel):
    with task_context(m, task):
        return measure(m, panel, next(m.parameters()).device)


def replay_indices(q, task, panel):
    count = len(panel) // (2 if panel.mechanism.episodic else 1)
    g = torch.Generator().manual_seed(seed(q["id"], task, "buffer"))
    return torch.randperm(count, generator=g)[
        : min(settings()["replay_units"], count)
    ].tolist()


def buffer_record(q, panels):
    result = {}
    byte_count = 0
    examples = 0
    for t, p in panels.items():
        ids = replay_indices(q, t, p)
        calls = 2 if p.mechanism.episodic else 1
        result[t] = dict(
            indices=ids, panel_sha=p.sha256, units=len(ids), calls_per_unit=calls
        )
        examples += len(ids) * calls
        byte_count += len(ids) * calls * (8 * 48 * 4 + 8)
    return dict(
        tasks=result,
        units=sum(v["units"] for v in result.values()),
        examples=examples,
        bytes=byte_count,
        storage="reconstructible indices into deterministic train panels; bytes if materialized",
    )


def loss_batch(m, p, indices, device):
    tokens, labels, _ = p.device_tensors(device)
    ids = torch.as_tensor(indices, device=device)
    if p.mechanism.episodic:
        tokens = tokens.reshape(-1, 2, 8, 48)
        labels = labels.reshape(-1, 2)
        x, y = tokens[ids], labels[ids]
        z, s, w = m(x[:, 0], {})
        z2, _, w2 = m(x[:, 1], s)
        return (
            (F.cross_entropy(z, y[:, 0]) + F.cross_entropy(z2, y[:, 1])) / 2,
            w + w2,
            len(ids) * 2,
        )
    z, _, w = m(tokens[ids], {})
    return F.cross_entropy(z, labels[ids]), w, len(ids)


def fit(
    m,
    task,
    train,
    inners,
    *,
    updates,
    stream,
    directory,
    past=None,
    q=None,
    horizons=(),
    device="cpu",
    pause=None,
    replay=8,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = settings()
    dev = torch.device(device)
    m.to(dev)
    m.active_task = task
    past = past or {}
    if replay not in (0, 8, 16):
        raise ValueError("replay must be 0, 8 or 16")
    if past and replay == 0:
        raise ValueError("past with zero replay")
    if not past:
        replay = 0
    buf = (
        buffer_record(q, past) if past else dict(tasks={}, units=0, examples=0, bytes=0)
    )
    if buf["units"] > 384:
        raise ValueError("buffer budget")
    unit_count = len(train) // (2 if train.mechanism.episodic else 1)
    rng = torch.Generator().manual_seed(stream)
    schedule = torch.randint(unit_count, (updates, 32), generator=rng)
    past_keys = sorted(past)
    replay_schedule = torch.randint(2**30, (updates, 16), generator=rng)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], foreach=False
    )
    identity = dict(
        initial=fingerprint(m),
        task=task,
        train=train.sha256,
        inners={t: p.sha256 for t, p in inners.items()},
        updates=updates,
        stream=stream,
        replay=replay,
        buffer=buf,
        horizons=list(horizons),
        device=str(dev),
        cfg=cfg,
    )
    path = directory / "checkpoint.json"
    start = 0
    elapsed = 0.0
    examples = 0
    writes = 0
    curves = []

    def metrics(step):
        return dict(
            update=step, tasks={t: measure_task(m, t, p) for t, p in inners.items()}
        )

    if path.exists():
        ck = load_checkpoint(path, device=dev)
        if ck["identity"] != identity:
            raise ValueError("resume identity changed")
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        start, elapsed, examples, writes, curves = (
            ck[k] for k in ("update", "seconds", "examples", "writes", "curves")
        )
    else:
        curves = [metrics(0)]
    began = time.perf_counter()
    for step in range(start + 1, updates + 1):
        m.train()
        opt.zero_grad(set_to_none=True)
        m.active_task = task
        loss, w, n = loss_batch(m, train, schedule[step - 1, : 32 - replay], dev)
        if past:
            t = past_keys[(step - 1) % len(past_keys)]
            ids = buf["tasks"][t]["indices"]
            rid = [ids[int(v) % len(ids)] for v in replay_schedule[step - 1, :replay]]
            with task_context(m, t):
                replay_loss, rw, rn = loss_batch(m, past[t], rid, dev)
            loss = (1 - identity["replay"] / 32) * loss + (
                identity["replay"] / 32
            ) * replay_loss
            w += rw
            n += rn
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            params, cfg["gradient_clip"], foreach=False, error_if_nonfinite=True
        )
        opt.step()
        if not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("nonfinite weights")
        examples += int(n)
        writes += int(w)
        if step in horizons or step == updates:
            curves.append(metrics(step))
        if step % cfg["checkpoint_interval"] == 0 or step == updates or step == pause:
            ck = dict(
                identity=identity,
                description=m.description(),
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                rng=capture_rng(),
                update=step,
                curves=curves,
                seconds=elapsed + time.perf_counter() - began,
                examples=examples,
                writes=writes,
                state={},
                episode_boundary=True,
            )
            save_checkpoint(path, ck)
            if step in horizons:
                save_checkpoint(directory / f"horizon_{step}.json", ck)
            session_guard()
        if step == pause:
            return dict(status="PAUSED", update=step)
    return dict(
        status="COMPLETE",
        updates=updates,
        # Use the persisted terminal value so interrupted callers can reconstruct
        # byte-identical immutable result records after the fit has completed.
        seconds=elapsed if start == updates else ck["seconds"],
        examples=examples,
        writes=writes,
        curves=curves,
        buffer=buf,
        fingerprint=fingerprint(m),
        checkpoint=str(path),
    )
