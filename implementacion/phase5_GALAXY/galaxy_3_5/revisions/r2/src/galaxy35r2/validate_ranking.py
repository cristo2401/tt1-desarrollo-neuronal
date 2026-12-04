"""Outcome-blind exactness and timing audit; does not fit an evaluator."""

import time
from pathlib import Path

import numpy as np
import torch
from galaxy35.common import initialize
from neurodev_galaxy2.durability import load_checkpoint
from neurodev_galaxy2.provenance import file_sha256

from . import ranking_fast
from .common import ART, put
from .models import objective


def run():
    initialize()
    data = load_checkpoint(ART / "learning/dataset.json", device=torch.device("cpu"))
    targets, pools = data["targets"], data["pool_ids"]
    comparisons, times = [], {"original": [], "optimized": []}
    for device in ("cpu", "cuda"):
        for start in range(0, len(targets), 256):
            target, groups = (
                targets[start : start + 256].to(device),
                pools[start : start + 256].to(device),
            )
            gen = torch.Generator().manual_seed(352016 + start)
            a = torch.randn(len(target), 2, generator=gen).to(device).requires_grad_()
            b = a.detach().clone().requires_grad_()
            before, after = (
                objective(a, target, groups),
                ranking_fast.objective(b, target, groups),
            )
            before.backward()
            after.backward()
            if not torch.equal(before, after) or not torch.equal(a.grad, b.grad):
                raise AssertionError(
                    "objective/gradient not bit-identical on registered margins"
                )
            comparisons.append(
                {"device": device, "rows": len(target), "bit_identical": True}
            )
    target, groups = targets[:256].cuda(), pools[:256].cuda()
    for iteration in range(24):
        for name, function in (
            ("original", objective),
            ("optimized", ranking_fast.objective),
        ):
            value = torch.zeros_like(target, requires_grad=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            function(value, target, groups).backward()
            torch.cuda.synchronize()
            if iteration >= 4:
                times[name].append(time.perf_counter() - start)
    means = {k: float(np.mean(v)) for k, v in times.items()}
    return put(
        ART / "ranking_exactness_timing.json",
        {
            "comparisons": comparisons,
            "samples_seconds": times,
            "means_seconds": means,
            "speedup": means["original"] / means["optimized"],
            "fits": 0,
            "source_sha256": file_sha256(Path(ranking_fast.__file__)),
            "quality_used_for_optimization": False,
            "all_registered_targets_checked": True,
        },
    )


if __name__ == "__main__":
    print(run())
