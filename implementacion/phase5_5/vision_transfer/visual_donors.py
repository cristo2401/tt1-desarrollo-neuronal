"""Supply the same prior visual curriculum to the modular organism and CNN."""
import hashlib
import json

import torch

from data import DATASETS, SEEDS, image_tensors, partition, read_images, stream
from inheritance import DESTINATION, install_donor
from run import Life, ORIGINAL, OUT, read_records


def load_dataset(name):
    images, labels = read_images(name)
    pixels, tokens = image_tensors(images, partition(labels, int(labels.max()) + 1)[0])
    return labels, pixels, tokens, torch.from_numpy(labels).cuda()


def learn_visual_donors(bank, folder):
    labels, pixels, tokens, y = load_dataset("fashion-mnist")
    for seed, ancestor in zip(SEEDS, range(5501, 5506), strict=True):
        path = ORIGINAL / "canonical/lifetimes" / f"{ancestor}_JOINT_RL.pt"
        donor = torch.load(path, map_location="cpu", weights_only=True)
        assert donor["seed"] == ancestor
        flow = stream(labels, 10, seed, mixed=True)
        for policy in ("joint", "cnn"):
            x = tokens if policy == "joint" else pixels
            life = Life("fashion-mnist", policy, seed, x, y, 10, flow, bank)
            if policy == "joint":
                install_donor(life, donor, learned=True)
            report = life.execute(labels, mixed=True)
            payload = dict(state_dict=life.model.state_dict(), seed=seed, source_accuracy=report["top1"])
            if policy == "joint":
                payload.update(condition="JOINT_RL", kinds=[k.value for k in life.model.kinds],
                               genome=life.genome, counts=life.counts, ancestor=ancestor,
                               ancestor_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            target = folder / f"fashion_{seed}_{policy}.pt"
            torch.save(payload, target)
            target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
            print("fashion-mnist", seed, policy, round(report["top1"] * 100, 2), flush=True)


def install_cnn(model, donor):
    state = model.state_dict()
    source = donor["state_dict"]
    # The final linear layer predicts clothing classes in the source.
    output_prefix = str(len(model) - 1) + "."
    assert set(source) == set(state)
    for key, weights in source.items():
        if key.startswith(output_prefix):
            continue
        if key == "0.weight" and state[key].shape[1] == 3:
            weights = weights.repeat(1, 3, 1, 1) / 3
        assert state[key].shape == weights.shape
        state[key] = weights
    model.load_state_dict(state, strict=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    folder = DESTINATION / "fashion"
    folder.mkdir(parents=True, exist_ok=True)
    learn_visual_donors(bank, folder)
    for name in DATASETS:
        labels, pixels, tokens, y = load_dataset(name)
        classes = int(labels.max()) + 1
        for seed in SEEDS:
            flow = stream(labels, classes, seed)
            for policy in ("joint", "cnn"):
                path = folder / f"fashion_{seed}_{policy}.pt"
                donor = torch.load(path, map_location="cpu", weights_only=True)
                assert donor["seed"] == seed
                x = tokens if policy == "joint" else pixels
                life = Life(name, policy, seed, x, y, classes, flow, bank)
                if policy == "joint":
                    install_donor(life, donor, learned=True)
                else:
                    install_cnn(life.model, donor)
                row = life.execute(labels)
                base = json.loads((OUT / f"{name}_{seed}_{policy}.json").read_text())
                assert all(row[key] == base[key] for key in ("n", "exam_hash", "stream_hash"))
                row.update(source_accuracy=donor["source_accuracy"], donor_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                target = folder / f"{name}_{seed}_{policy}.json"
                target.write_text(json.dumps(row, indent=2) + "\n")
                print(name, seed, policy, round(row["top1"] * 100, 2), flush=True)
                del life
        del tokens, pixels, x, y


if __name__ == "__main__":
    main()
