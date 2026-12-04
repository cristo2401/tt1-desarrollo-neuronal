"""Repeat the early and residual visual organisms on paired, newly held-out images."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import DATASETS, FILE, Life, ORIGINAL, VisualLife, image_tensors, load_controller, partition, pools, read_images, read_records, signature, stream, write_json
from residual import CONTROL, DIR, ResidualLife
from warm import WARM, install
from inheritance import DESTINATION, install_donor
from visual_donors import install_cnn

SEEDS = range(981, 986)
ARMS = ("patch_old", "early_old", "early_visual", "res_old", "res_visual", "res_no_add", "cnn")


def partitions(name, labels):
    classes = int(labels.max()) + 1
    eligible, valid, prior_exam = pools(labels)[1] if name == "cifar10" else partition(labels, classes)
    rng = np.random.default_rng(201223)
    exam, train = [], []
    for k in range(classes):
        group = rng.permutation(eligible[labels[eligible] == k])
        exam.extend(group[:5000 // classes])
        train.extend(group[5000 // classes:])
    train, exam = rng.permutation(train), rng.permutation(exam)
    assert len(np.unique(np.concatenate([train, valid, prior_exam, exam]))) == sum(map(len, (train, valid, prior_exam, exam)))
    return train, valid, exam


def weights_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        parts = partitions(name, labels)
        pixels, tokens = image_tensors(images, parts[0])
        y = torch.from_numpy(labels).cuda()
        for i, seed in enumerate(SEEDS):
            flow = stream(labels, classes, seed, mixed=True, steps=256, parts=parts)
            for arm in ARMS:
                path = HERE / "controllers" / f"{name}_{seed}_{arm}.json"
                if path.exists() and json.loads(path.read_text()).get("deterministic"):
                    continue
                if arm == "patch_old":
                    donor = DESTINATION / "fashion" / f"fashion_{901+i}_joint.pt"
                    life = Life(name, "joint", seed, tokens, y, classes, flow, bank)
                    install_donor(life, torch.load(donor, map_location="cpu", weights_only=True), True)
                elif arm == "cnn":
                    donor = WARM / f"fashion_{941+i}_cnn.pt"
                    life = Life(name, "cnn", seed, pixels, y, classes, flow, bank)
                    install_cnn(life.model, {"state_dict": torch.load(donor, map_location="cpu", weights_only=True)["weights"]})
                else:
                    early = arm.startswith("early")
                    factory = VisualLife if early else ResidualLife
                    donor = WARM / f"fashion_{941+i}_visual.pt" if early else DIR / f"fashion_{941+i}.pt"
                    life = factory(name, "joint", seed, pixels, tokens, y, classes, flow, bank)
                    if not arm.endswith("old"):
                        # Loading a frozen actor initializes a temporary CPU network.
                        # Preserve the RNG used for any newly constructed experts.
                        with torch.random.fork_rng(devices=[]):
                            life.control = load_controller(FILE if early else CONTROL, torch.device("cpu"))
                    install(life, torch.load(donor, map_location="cpu", weights_only=True))
                if arm.startswith("res_") or arm == "cnn":
                    # The spatial map is always 8x8. Non-overlapping 2x2 averaging
                    # equals adaptive 8x8 -> 4x4, with a deterministic CUDA backward.
                    parent, index = (life.model, 11) if arm == "cnn" else (life.model.classifier, 0)
                    assert isinstance(parent[index], torch.nn.AdaptiveAvgPool2d)
                    parent[index] = torch.nn.AvgPool2d(2, stride=2)
                torch.manual_seed(seed + 58000)
                initial = weights_hash(life.model)
                initial_params = life.params()
                row = life.execute(labels, mixed=True, allow_growth=arm != "res_no_add")
                row.update(arm=arm, deterministic=True, rng_aligned=True, donor_sha256=hashlib.sha256(donor.read_bytes()).hexdigest(),
                           initial_sha256=initial, initial_params=initial_params, train_hash=signature(parts[0]))
                write_json(path, row)
                print(name, seed, arm, round(100*row["top1"],2), row["additions"], flush=True)
                del life
        del pixels, tokens, y


if __name__ == "__main__":
    main()
