"""Transfer paired canonical organisms into the original incremental vision pilot."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from data import DATASETS, SEEDS, image_tensors, partition, read_images, stream
from run import ExpertKind, Life, ORIGINAL, OUT, read_records


DESTINATION = Path(__file__).resolve().parent / "results_inheritance"


def install_donor(life, donor, learned):
    model = life.model
    assert donor["condition"] == "JOINT_RL" and donor["kinds"][0] == "MLP"
    for kind in donor["kinds"][1:]:
        index = model.add_expert(ExpertKind(kind))
        model.expose(index)
        life.opt.add_param_group({"params": model.experts[index].parameters()})
    state = model.state_dict()
    source = donor["state_dict"]
    assert state.keys() == source.keys()
    for key, old in source.items():
        if key.startswith("head."):
            assert old.shape[0] in (2, 10) and state[key].shape[0] in (10, 100)
            continue
        if key == "stem.0.weight" and state[key].shape != old.shape:
            assert old.shape == (48, 16) and state[key].shape == (48, 48)
            if not learned:
                # Match the donor-width random initialization before RGB lifting.
                generator = torch.Generator().manual_seed(100000 + life.seed)
                old = torch.empty_like(old).uniform_(-0.25, 0.25, generator=generator)
            state[key] = old.repeat(1, 3) / 3
        else:
            assert state[key].shape == old.shape
            if learned:
                state[key] = old
    model.load_state_dict(state, strict=True)
    life.genome = tuple(donor["genome"])
    life.counts = list(donor["counts"])
    assert {id(p) for group in life.opt.param_groups for p in group["params"]} == {
        id(p) for p in model.parameters()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    DESTINATION.mkdir(exist_ok=True)
    for name in args.datasets:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        pixels, tokens = image_tensors(images, partition(labels, classes)[0])
        del pixels
        y = torch.from_numpy(labels).cuda()
        for seed, donor_seed in zip(SEEDS, range(5501, 5506), strict=True):
            path = ORIGINAL / "canonical/lifetimes" / f"{donor_seed}_JOINT_RL.pt"
            donor = torch.load(path, map_location="cpu", weights_only=True)
            assert donor["seed"] == donor_seed
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            flow = stream(labels, classes, seed)
            pilot = json.loads((OUT / f"{name}_{seed}_joint.json").read_text())
            for arm in ("reset", "inherited"):
                target = DESTINATION / f"{name}_{seed}_{arm}.json"
                life = Life(name, "joint", seed, tokens, y, classes, flow, bank)
                install_donor(life, donor, learned=arm == "inherited")
                head_hash = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes()
                                         for t in life.model.head.parameters())).hexdigest()
                if arm == "reset":
                    reset_head_hash = head_hash
                assert head_hash == reset_head_hash
                row = life.execute(labels)
                assert all(row[key] == pilot[key] for key in ("n", "exam_hash", "stream_hash"))
                row.update(arm=arm, donor=donor_seed, donor_sha256=source_hash,
                           donor_history=donor["history"], starting_experts=donor["kinds"],
                           starting_genome=donor["genome"], starting_counts=donor["counts"],
                           initial_head_sha256=head_hash)
                tmp = target.with_suffix(".partial")
                tmp.write_text(json.dumps(row, indent=2) + "\n")
                tmp.replace(target)
                print(name, seed, arm, round(row["top1"] * 100, 2), flush=True)
                del life
        del tokens, y


if __name__ == "__main__":
    main()
