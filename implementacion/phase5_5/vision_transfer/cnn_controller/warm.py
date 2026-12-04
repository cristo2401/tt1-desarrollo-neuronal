"""Retain a CNN organism's visual development across datasets with different labels."""

import hashlib

import torch

from experiment import (
    DATASETS,
    FILE,
    HERE,
    Life,
    ORIGINAL,
    TARGET_SEEDS,
    VisualLife,
    image_tensors,
    load_controller,
    partition,
    pools,
    read_images,
    read_records,
    stream,
    write_json,
)
from run import ExpertKind
from visual_donors import install_cnn

WARM = HERE / "inherited"


def export_body(life, stats, channels, classes):
    payload = dict(
        weights=life.model.state_dict(),
        seed=life.seed,
        mean=stats[0],
        sd=stats[1],
        channels=channels,
        classes=classes,
    )
    if hasattr(life.model, "kinds"):
        payload.update(
            kinds=[k.value for k in life.model.kinds],
            counts=life.counts,
            genome=life.genome,
            previous=life.previous,
            running=life.running,
            descriptors=life.descriptors,
            controller_sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
        )
    return payload


def train_sources(bank):
    images, labels = read_images("fashion-mnist")
    _, parts = pools(labels)
    pixels, tokens, stats = image_tensors(images, parts[0], return_stats=True)
    y = torch.from_numpy(labels).cuda()
    for seed in TARGET_SEEDS:
        flow = stream(labels, 10, seed, mixed=True, parts=parts)
        for arm in ("visual", "cnn"):
            path = WARM / f"fashion_{seed}_{arm}.pt"
            if arm == "visual":
                life = VisualLife("fashion-mnist", "joint", seed, pixels, tokens, y, 10, flow, bank)
                life.control = load_controller(FILE, torch.device("cpu"))
            else:
                life = Life("fashion-mnist", "cnn", seed, pixels, y, 10, flow, bank)
            report = life.execute(labels, mixed=True)
            torch.save(export_body(life, stats, 1, 10), path)
            write_json(path.with_suffix(".json"), report)
            print("Práctica visual", seed, arm, round(report["top1"] * 100, 2), flush=True)


def install(life, donor):
    for name in donor["kinds"][1:]:
        route = life.model.add_expert(ExpertKind(name))
        life.model.expose(route)
        life.opt.add_param_group({"params": life.model.experts[route].parameters()})
    state = life.model.state_dict()
    assert state.keys() == donor["weights"].keys()
    for key, value in donor["weights"].items():
        if key.startswith(("head.", "classifier.2.")):
            continue
        if key in ("spatial_features.0.weight", "features.0.weight") and state[key].shape[1] == 3:
            value = value.repeat(1, 3, 1, 1) / 3
        assert value.shape == state[key].shape
        state[key] = value
    life.model.load_state_dict(state)
    life.genome = tuple(donor["genome"])
    life.counts = list(donor["counts"])


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    WARM.mkdir(exist_ok=True)
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    train_sources(bank)
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        parts = pools(labels)[1] if name == "cifar10" else partition(labels, classes)
        pixels, tokens, stats = image_tensors(images, parts[0], return_stats=True)
        y = torch.from_numpy(labels).cuda()
        for seed in TARGET_SEEDS:
            flow = stream(labels, classes, seed, parts=parts)
            for arm in ("visual", "original", "cnn"):
                source_arm = "cnn" if arm == "cnn" else "visual"
                source_path = WARM / f"fashion_{seed}_{source_arm}.pt"
                donor = torch.load(source_path, map_location="cpu", weights_only=True)
                if arm == "cnn":
                    life = Life(name, "cnn", seed, pixels, y, classes, flow, bank)
                    install_cnn(life.model, {"state_dict": donor["weights"]})
                else:
                    life = VisualLife(name, "joint", seed, pixels, tokens, y, classes, flow, bank)
                    if arm == "visual":
                        life.control = load_controller(FILE, torch.device("cpu"))
                    install(life, donor)
                row = life.execute(labels)
                row.update(
                    arm=arm,
                    donor_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    initial_kinds=donor.get("kinds", []),
                )
                if seed == TARGET_SEEDS.start and arm == "visual":
                    torch.save(
                        export_body(life, stats, images.shape[1], classes),
                        WARM / f"{name}_organism.pt",
                    )
                write_json(WARM / f"{name}_{seed}_{arm}.json", row)
                print("Herencia", name, seed, arm, round(row["top1"] * 100, 2), flush=True)
                del life
        del pixels, tokens, y


if __name__ == "__main__":
    main()
