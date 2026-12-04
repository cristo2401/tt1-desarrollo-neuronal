"""Ejecuta el piloto de transferencia preregistrado con el controlador original."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from data import CACHE, BLOCKS, DATASETS, POLICIES, ROOT, SEEDS, STEPS, image_tensors, partition, read_images, signature, stream

for module_path in ("phase5/src", "phase5_5/src"):
    sys.path.insert(0, str(ROOT / module_path))
from neurodev_phase55.controller import load_controller, update_genome
from neurodev_phase55.curriculum import CampaignCondition, _select_existing_for_batch
from neurodev_phase55.modules import EXPERT_KINDS, ExpertKind, JointModularOrganism
from neurodev_phase55.trial_bank import read_records

OUT = Path(__file__).resolve().parent / "results"
ORIGINAL = ROOT / "phase5_5" / "artifacts"
MODES = {"joint": CampaignCondition.JOINT_RL, "phenotype": CampaignCondition.PHENOTYPE_ONLY_RL,
         "random_branch": CampaignCondition.RANDOM_SAFE}
SEAL = json.loads((ORIGINAL / "controller_freeze.json").read_text())


class SpatialCNN(nn.Sequential):
    def __init__(self, channels, classes):
        super().__init__(nn.Conv2d(channels, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.GELU(), nn.MaxPool2d(2),
                         nn.Conv2d(24, 48, 3, padding=1), nn.GroupNorm(6, 48), nn.GELU(), nn.MaxPool2d(2),
                         nn.Conv2d(48, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.AdaptiveAvgPool2d(4),
                         nn.Flatten(), nn.Linear(1024, classes))


class Life:
    def __init__(self, name, policy, seed, x, y, classes, stream_data, bank, backbone=0, model_input_dimension=None):
        self.name, self.policy, self.seed = name, policy, seed
        self.route_inputs = x
        self.x, self.y = x, y
        self.groups, self.blocks, self.valid, self.exam = stream_data
        self.bank, self.backbone = bank, backbone
        self.chooses_branch = policy in MODES
        self.modular = self.chooses_branch or policy in ("fixed", "fixed_conv1d")
        self.genome = (0.,) * len(EXPERT_KINDS)
        self.counts = [1] + [0] * (len(EXPERT_KINDS) - 1)
        self.previous = self.running = 0.
        self.descriptors = None
        self.control = None
        if policy in ("joint", "phenotype"):
            seal = SEAL["selected"][MODES[policy].value]
            path = ROOT / "phase5_5" / seal["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == seal["sha256"]
            self.control = load_controller(path, torch.device("cpu"))
        torch.manual_seed(seed)
        if self.modular:
            width = x.shape[-1] if model_input_dimension is None else model_input_dimension
            self.model = JointModularOrganism(input_dimension=width, classes=classes).cuda()
            if policy == "fixed_conv1d":
                self.model.expose(self.model.add_expert(ExpertKind.CONV1D))
        elif policy == "flat_mlp":
            self.model = nn.Sequential(nn.Flatten(), nn.Linear(x[0].numel(), 128), nn.GELU(), nn.Linear(128,64), nn.GELU(), nn.Linear(64,classes)).cuda()
        elif policy == "cnn":
            self.model = SpatialCNN(x.shape[1], classes).cuda().to(memory_format=torch.channels_last)
        else:
            self.model = nn.Linear(x.shape[-1], classes).cuda()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.0008, weight_decay=.0001, fused=True)
        self.routes, self.events, self.val_rows = [], [], []

    def route(self, idx, fraction, key):
        if not self.chooses_branch:
            return int(self.policy == "fixed_conv1d"), None, None
        expert, decision, desc, _ = _select_existing_for_batch(
            observations=self.route_inputs[idx], model=self.model, condition=MODES[self.policy], controller=self.control,
            reference_records=self.bank, counts=tuple(self.counts), genome=self.genome, step_fraction=fraction,
            previous_reward=self.previous, running_reward=self.running, previous_descriptors=self.descriptors,
            seed=self.seed + key, update_controller_memory=False, sample_controller_action=False)
        return expert, decision, desc

    def predict(self, idx, route):
        x = self.x[idx]
        return self.model(x, mode="hard", forced_index=route)[0] if self.modular else self.model(x)

    @torch.no_grad()
    def evaluate(self, idx, fraction, key):
        self.model.eval()
        hits = []
        for j, chunk in enumerate(np.array_split(idx, max(1, (len(idx) + 255) // 256))):
            route = self.route(chunk, fraction, key + j)[0]
            hits.append((self.predict(chunk, route).argmax(-1) == self.y[chunk]).cpu().numpy())
        return np.concatenate(hits)

    def execute(self, labels, mixed=False, *, allow_growth=True):
        start = time.perf_counter()
        for b, (current, replay, probe) in enumerate(self.blocks):
            route, decision, desc = self.route(probe, b / (BLOCKS - 1), b)
            added = False
            if self.chooses_branch:
                kind = decision.phenotype
                if allow_growth and kind not in self.model.kinds and len(self.model.kinds) < self.model.maximum_branches:
                    route = self.model.add_expert(kind)
                    self.model.expose(route)
                    self.opt.add_param_group({"params": self.model.experts[route].parameters()})
                    added = True
                self.counts[EXPERT_KINDS.index(self.model.kinds[route])] += 1
                if self.policy == "joint":
                    self.genome = update_genome(self.genome, decision.genotype_index, self.control.model.config.genome_step)
            self.routes.append(route)
            with torch.no_grad():
                initial = (self.predict(probe, route).argmax(-1) == self.y[probe]).float().mean().item()
            self.model.train()
            for step in range(len(current)):
                self.opt.zero_grad(set_to_none=True)
                logits = self.predict(current[step], route)
                loss = F.cross_entropy(logits.float(), self.y[current[step]])
                if b:
                    prev = self.routes[(step + self.seed) % b]
                    past = F.cross_entropy(self.predict(replay[step], prev).float(), self.y[replay[step]])
                    loss = (2 * loss + past) / 3
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 3.)
                self.opt.step()
            self.model.eval()
            with torch.no_grad():
                end = (self.predict(probe, route).argmax(-1) == self.y[probe]).float().mean().item()
            row = []
            for j, group in enumerate(self.groups if mixed else self.groups[:b + 1]):
                idx = self.valid[np.isin(labels[self.valid], group)]
                row.append(float(self.evaluate(idx, b / (BLOCKS - 1), 10000 + j).mean()))
            forgetting = np.mean([max(r[j] for r in self.val_rows if len(r) > j) - row[j] for j in range(b)]) if b else 0.
            if mixed and self.val_rows:
                forgetting = np.mean([max(r[j] for r in self.val_rows) - value for j,value in enumerate(row)])
            self.val_rows.append(row)
            self.previous = float(end - initial - .35 * forgetting - .01 * self.params() / 500000)
            self.running = .85 * self.running + .15 * self.previous
            self.descriptors = desc
            self.events.append(dict(block=b, added=added, choice=self.model.kinds[route].value if self.modular else self.policy,
                                    params=self.params(), classes=(list(range(len(self.groups.ravel()))) if mixed else self.groups[b].tolist())))
        hits = self.evaluate(self.exam, 1., 20000)
        return dict(dataset=self.name, policy=self.policy, seed=self.seed, n=len(hits), correct=int(hits.sum()),
                    top1=float(hits.mean()), final_by_block=[float(hits[np.isin(labels[self.exam], g)].mean()) for g in self.groups],
                    params=self.params(), external_backbone=self.backbone, additions=sum(e["added"] for e in self.events),
                    events=self.events, validation=self.val_rows, wall_s=time.perf_counter() - start,
                    stream_hash=signature(*(arr for block in self.blocks for arr in block)), exam_hash=signature(self.exam))

    def params(self):
        return sum(p.numel() for p in self.model.parameters())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--features", type=Path, default=CACHE / "features")
    parser.add_argument("--curriculum", choices=("incremental", "mixed"), default="incremental")
    parser.add_argument("--steps", type=int, choices=(64,256), default=STEPS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    output_dir = OUT if (args.curriculum == "incremental" and args.steps == STEPS) else OUT.parent / f"results_{args.curriculum}_{args.steps}"
    output_dir.mkdir(exist_ok=True)
    for name in args.datasets:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        pixels, tokens = image_tensors(images, partition(labels, classes)[0]) if set(args.policies) != {"dino"} else (None, None)
        features = None
        y = torch.from_numpy(labels).cuda()
        for seed in args.seeds:
            flow = stream(labels, classes, seed, args.curriculum == "mixed", args.steps)
            for policy in args.policies:
                out = output_dir / f"{name}_{seed}_{policy}.json"
                if out.exists():
                    continue
                backbone = 0
                if policy == "dino":
                    if features is None:
                        payload = torch.load(args.features / (name + ".pt"), map_location="cpu", weights_only=True)
                        assert payload["labels_hash"] == signature(labels)
                        features = payload["features"].cuda().float()
                    x, backbone = features, payload["backbone"]
                else:
                    x = pixels if policy in ("cnn","flat_mlp") else tokens
                life = Life(name, policy, seed, x, y, classes, flow, bank, backbone)
                row = life.execute(labels, args.curriculum == "mixed")
                row.update(curriculum=args.curriculum, steps_per_block=args.steps)
                tmp = out.with_suffix(f".{os.getpid()}.partial")
                tmp.write_text(json.dumps(row, indent=2) + "\n")
                tmp.replace(out)
                print(name, seed, policy, round(row["top1"]*100, 2), row["additions"], round(row["wall_s"], 1), flush=True)
                del life

if __name__ == "__main__":
    main()
