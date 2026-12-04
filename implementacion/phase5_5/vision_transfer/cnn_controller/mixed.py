"""Ordinary multiclass image classification with the same visual prior and budget."""

import hashlib
import json

import torch

from experiment import (
    ActionRecorder,
    DATASETS,
    HERE,
    Life,
    ORIGINAL,
    TARGET_SEEDS,
    image_tensors,
    load_controller,
    partition,
    pools,
    read_images,
    read_records,
    stream,
    write_json,
)
from residual import CONTROL, DIR, ResidualLife, checkpoint
from visual_donors import install_cnn
from warm import WARM, install

MIXED = HERE / "mixed"


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    MIXED.mkdir(exist_ok=True)
    info = json.loads((DIR / "fit.json").read_text())
    assert hashlib.sha256(CONTROL.read_bytes()).hexdigest() == info["controller_sha256"]
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        parts = pools(labels)[1] if name == "cifar10" else partition(labels, classes)
        pixels, tokens, stats = image_tensors(images, parts[0], return_stats=True)
        y = torch.from_numpy(labels).cuda()
        for seed in TARGET_SEEDS:
            flow = stream(labels, classes, seed, mixed=True, steps=256, parts=parts)
            for arm in ("visual", "constant", "cnn", "original"):
                row_path = MIXED / f"{name}_{seed}_{arm}.json"
                if row_path.exists():
                    continue
                if arm == "cnn":
                    life = Life(name, "cnn", seed, pixels, y, classes, flow, bank)
                    donor = WARM / f"fashion_{seed}_cnn.pt"
                    saved = torch.load(donor, map_location="cpu", weights_only=True)
                    install_cnn(life.model, {"state_dict": saved["weights"]})
                else:
                    life = ResidualLife(name, "joint", seed, pixels, tokens, y, classes, flow, bank)
                    if arm != "original":
                        life.control = load_controller(CONTROL, torch.device("cpu"))
                    if arm == "constant":
                        life.control = ActionRecorder(life.control, info["constant_expert"])
                    donor = DIR / f"fashion_{seed}.pt"
                    saved = torch.load(donor, map_location="cpu", weights_only=True)
                    install(life, saved)
                row = life.execute(labels, mixed=True)
                row.update(arm=arm, donor_sha256=hashlib.sha256(donor.read_bytes()).hexdigest())
                if seed == TARGET_SEEDS.start and arm == "visual":
                    torch.save(
                        checkpoint(life, stats, images.shape[1], classes),
                        MIXED / f"{name}_visual.pt",
                    )
                write_json(row_path, row)
                print(
                    "Multiclase mezclada", name, seed, arm, round(row["top1"] * 100, 2), flush=True
                )
                del life
        del pixels, tokens, y


if __name__ == "__main__":
    main()
