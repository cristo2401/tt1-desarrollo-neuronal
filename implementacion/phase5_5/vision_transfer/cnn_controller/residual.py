"""Keep the complete spatial CNN classifier and learn optional residual experts."""

import hashlib
import json

import torch
from torch import nn

from experiment import (
    ActionRecorder,
    DATASETS,
    HERE,
    Life,
    ORIGINAL,
    TARGET_SEEDS,
    TeacherComparison,
    collect,
    fit,
    image_tensors,
    load_controller,
    partition,
    pools,
    read_images,
    read_records,
    signature,
    stream,
    write_json,
)
from neurodev_phase55.modules import ExpertKind, build_expert
from run import SpatialCNN
from warm import export_body, install

DIR = HERE / "residual"
CONTROL = DIR / "visual_controller.pt"


class ResidualExpert(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.expert = build_expert(kind, 64)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, feature_map):
        tokens = feature_map.flatten(2).transpose(1, 2)
        delta = self.expert(tokens).transpose(1, 2).reshape_as(feature_map)
        return feature_map + self.gate * delta


class ResidualBody(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        cnn = SpatialCNN(channels, classes)
        layers = list(cnn.children())
        self.features = nn.Sequential(*layers[:-3])
        self.classifier = nn.Sequential(*layers[-3:])
        self.kinds = [ExpertKind.MLP]
        self.maximum_branches = 6
        self.experts = nn.ModuleList([ResidualExpert(self.kinds[0])])

    def add_expert(self, kind):
        if len(self.kinds) >= self.maximum_branches:
            raise ValueError("maximum branch count reached")
        self.experts.append(ResidualExpert(kind).to(next(self.parameters()).device))
        self.kinds.append(kind)
        return len(self.kinds) - 1

    def expose(self, index):
        self.experts[index].requires_grad_(True)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, pixels, route):
        return self.classifier(self.experts[route](self.features(pixels)))


class ResidualLife(Life):
    def __init__(self, name, policy, seed, pixels, tokens, y, classes, flow, bank):
        super().__init__(name, policy, seed, tokens, y, classes, flow, bank)
        self.x = pixels
        torch.manual_seed(seed)
        self.model = ResidualBody(pixels.shape[1], classes).cuda()
        self.model.features.to(memory_format=torch.channels_last)
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=0.0008, weight_decay=0.0001, fused=True
        )

    def predict(self, idx, route):
        return self.model(self.x[idx], route)


class ResidualTeacher(TeacherComparison, ResidualLife):
    pass


def checkpoint(life, stats, channels, classes):
    data = export_body(life, stats, channels, classes)
    data.update(
        architecture="residual", controller_sha256=hashlib.sha256(CONTROL.read_bytes()).hexdigest()
    )
    return data


def make_donors(bank):
    images, labels = read_images("fashion-mnist")
    _, parts = pools(labels)
    pixels, tokens, stats = image_tensors(images, parts[0], return_stats=True)
    y = torch.from_numpy(labels).cuda()
    for seed in TARGET_SEEDS:
        flow = stream(labels, 10, seed, mixed=True, parts=parts)
        life = ResidualLife("fashion-mnist", "joint", seed, pixels, tokens, y, 10, flow, bank)
        life.control = load_controller(CONTROL, torch.device("cpu"))
        row = life.execute(labels, mixed=True)
        torch.save(checkpoint(life, stats, 1, 10), DIR / f"fashion_{seed}.pt")
        write_json(DIR / f"fashion_{seed}.json", row)


def run_destinations(bank):
    fit_info = json.loads((DIR / "fit.json").read_text())
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        parts = pools(labels)[1] if name == "cifar10" else partition(labels, classes)
        pixels, tokens, stats = image_tensors(images, parts[0], return_stats=True)
        y = torch.from_numpy(labels).cuda()
        for seed in TARGET_SEEDS:
            flow = stream(labels, classes, seed, parts=parts)
            path = DIR / f"fashion_{seed}.pt"
            donor = torch.load(path, map_location="cpu", weights_only=True)
            for arm in ("visual", "original", "constant", "warm_visual", "warm_original"):
                life = ResidualLife(name, "joint", seed, pixels, tokens, y, classes, flow, bank)
                if arm in ("visual", "warm_visual"):
                    life.control = load_controller(CONTROL, torch.device("cpu"))
                if arm == "constant":
                    life.control = ActionRecorder(life.control, fit_info["constant_expert"])
                if arm.startswith("warm"):
                    install(life, donor)
                else:
                    torch.manual_seed(seed)
                    reference = (
                        SpatialCNN(images.shape[1], classes)
                        .cuda()
                        .to(memory_format=torch.channels_last)
                    )
                    with torch.no_grad():
                        probe = flow[1][0][2][:16]
                        expected = reference(pixels[probe])
                        torch.testing.assert_close(
                            life.predict(probe, 0), expected, atol=2e-5, rtol=2e-5
                        )
                    del reference
                row = life.execute(labels)
                row.update(
                    arm=arm,
                    train_hash=signature(parts[0]),
                    gates=[float(e.gate.detach()) for e in life.model.experts],
                )
                if arm.startswith("warm"):
                    row.update(donor_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                if arm in ("visual", "warm_visual") and seed == TARGET_SEEDS.start:
                    torch.save(
                        checkpoint(life, stats, images.shape[1], classes), DIR / f"{name}_{arm}.pt"
                    )
                write_json(DIR / f"{name}_{seed}_{arm}.json", row)
                print("CNN residual", name, seed, arm, round(row["top1"] * 100, 2), flush=True)
                del life
        del pixels, tokens, y


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    collect(bank, DIR, ResidualTeacher)
    fit(DIR)
    make_donors(bank)
    run_destinations(bank)
