"""Fit the original branch selector to paired consequences on real CNN organisms."""

import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data import DATASETS, image_tensors, partition, read_images, signature, stream
from run import EXPERT_KINDS, Life, ORIGINAL, SEAL, load_controller, read_records
from shared_cnn import VisualLife
from neurodev_phase55.controller import save_controller

SOURCES = ("fashion-mnist", "kmnist", "cifar10")
ARMS = ("visual", "original", "constant", "fixed", "random_branch", "cnn")
FILE = HERE / "visual_controller.pt"
BASE = ORIGINAL.parent / SEAL["selected"]["JOINT_RL"]["path"]
TARGET_SEEDS = range(941, 946)
SOURCE_SEEDS = range(8201, 8207)


def write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def pools(labels):
    classes = int(labels.max()) + 1
    training, valid, exam = partition(labels, classes)
    rng = np.random.default_rng(79131)
    meta, support, rest = [], [], []
    for k in range(classes):
        group = rng.permutation(training[labels[training] == k])
        meta.extend(group[:1000])
        support.extend(group[1000:1100])
        rest.extend(group[1100:])
    meta, support, rest = [rng.permutation(a) for a in (meta, support, rest)]
    assert len(np.unique(np.concatenate((meta, support, rest, valid, exam)))) == len(labels)
    return (meta, support, support), (rest, valid, exam)


class ActionRecorder:
    def __init__(self, actor, constant=None):
        self.actor, self.model, self.constant = actor, actor.model, constant
        self.state = None

    def decide(self, state):
        self.state = state.detach().clone()
        result = self.actor.decide(state)
        if self.constant is not None:
            result = replace(result, phenotype_index=self.constant)
        return result


class TeacherComparison:
    """Measure each action from the same weights, optimizer, batches and history."""

    def learn_from(self, labels):
        self.control = ActionRecorder(self.control)
        self.labels = labels
        self.rows = []
        self.rng = np.random.default_rng(self.seed)
        report = self.execute(labels)
        self.route_examples(len(self.rows), self.groups, 1.0)
        return self.rows, report

    @torch.no_grad()
    def route_examples(self, key, groups, fraction):
        available = np.flatnonzero(np.isin(self.labels[self.valid], np.ravel(groups)))
        if len(self.model.kinds) < 2:
            return
        for _ in range(2):
            idx = self.valid[self.rng.choice(available, min(192, len(available)), replace=False)]
            super().route(idx, fraction, 5000 + key)
            rewards = [None] * len(EXPERT_KINDS)
            self.model.eval()
            for index, kind in enumerate(self.model.kinds):
                rewards[EXPERT_KINDS.index(kind)] = -float(
                    F.cross_entropy(self.predict(idx, index), self.y[idx])
                )
            self.rows.append(
                dict(state=self.control.state.tolist(), utility=rewards, role="inference")
            )

    def trial(self, kind, block, current_test, past_tests):
        twin = copy.copy(self)
        twin.model, twin.opt = copy.deepcopy((self.model, self.opt))
        if isinstance(twin, VisualLife):
            twin.spatial = twin.model.spatial_features
        if kind in twin.model.kinds:
            index = twin.model.kinds.index(kind)
        else:
            index = twin.model.add_expert(kind)
            twin.model.expose(index)
            twin.opt.add_param_group({"params": twin.model.experts[index].parameters()})
        current, replay, _ = self.blocks[block]
        twin.model.train()
        for step, idx in enumerate(current[:8]):
            twin.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(twin.predict(idx, index), twin.y[idx])
            if block:
                past = replay[step]
                route = twin.routes[(step + self.seed) % block]
                loss = (2 * loss + F.cross_entropy(twin.predict(past, route), twin.y[past])) / 3
            loss.backward()
            torch.nn.utils.clip_grad_norm_(twin.model.parameters(), 3.0)
            twin.opt.step()
        twin.model.eval()
        with torch.no_grad():
            loss = F.cross_entropy(twin.predict(current_test, index), twin.y[current_test])
            if past_tests:
                old = [
                    F.cross_entropy(twin.predict(idx, route), twin.y[idx])
                    for route, idx in past_tests
                ]
                loss = 0.5 * (loss + torch.stack(old).mean())
            return -float(loss)

    def route(self, idx, fraction, key):
        route, decision, descriptors = super().route(idx, fraction, key)
        if not 0 <= key < len(self.groups):
            return route, decision, descriptors
        state = self.control.state.tolist()
        if key:
            self.route_examples(key, self.groups[:key], fraction)
        tests = []
        for group in self.groups[: key + 1]:
            rows = self.valid[np.isin(self.labels[self.valid], group)]
            tests.append(self.rng.choice(rows, min(160, len(rows)), replace=False))
        utilities = []
        for kind in EXPERT_KINDS:
            # Cloning must not advance the live organism's random stream.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(13 * self.seed + key)
                utilities.append(
                    self.trial(
                        kind, key, tests[-1], list(zip(self.routes, tests[:-1], strict=True))
                    )
                )
        best = int(np.argmax(utilities))
        chosen = best if self.rng.random() < 0.65 else int(self.rng.integers(len(EXPERT_KINDS)))
        self.rows.append(
            dict(state=state, utility=utilities, role="growth", block=key, action=chosen)
        )
        kind = EXPERT_KINDS[chosen]
        if kind in self.model.kinds:
            route = self.model.kinds.index(kind)
        return route, replace(decision, phenotype_index=chosen), descriptors


class TeacherLife(TeacherComparison, VisualLife):
    pass


def collect(bank, directory=HERE, teacher_type=TeacherLife):
    for name in SOURCES:
        images, labels = read_images(name)
        source, _ = pools(labels)
        pixels, tokens = image_tensors(images, source[0])
        y = torch.from_numpy(labels).cuda()
        for seed in SOURCE_SEEDS:
            path = directory / "source" / f"{name}_{seed}.json"
            if path.exists():
                continue
            flow = stream(labels, 10, seed, parts=source)
            life = teacher_type(name, "joint", seed, pixels, tokens, y, 10, flow, bank)
            rows, report = life.learn_from(labels)
            write_json(
                path,
                dict(
                    rows=rows,
                    report=report,
                    train_hash=signature(source[0]),
                    source_validation_hash=signature(source[1]),
                ),
            )
            print(
                "Fuentes",
                name,
                seed,
                "decisiones",
                sum(r["role"] == "growth" for r in rows),
                flush=True,
            )
            del life
        del pixels, tokens, y


def fit(directory=HERE):
    rows = []
    for name in SOURCES:
        for seed in SOURCE_SEEDS:
            rows.extend(
                json.loads((directory / "source" / f"{name}_{seed}.json").read_text())["rows"]
            )
    actor = load_controller(BASE, torch.device("cpu"))
    before = {k: v.detach().clone() for k, v in actor.model.state_dict().items()}
    states = actor.normalizer.apply(torch.tensor([r["state"] for r in rows]))
    targets = []
    growth_advantages = []
    for row in rows:
        u = np.array([np.nan if v is None else v for v in row["utility"]])
        mask = np.isfinite(u)
        advantages = (u[mask] - u[mask].mean()) / max(0.08, u[mask].std())
        t = np.zeros(len(u))
        t[mask] = torch.tensor(advantages).softmax(0).numpy()
        targets.append(t)
        if row["role"] == "growth":
            growth_advantages.append(advantages)
    constant = int(np.argmax(np.mean(growth_advantages, axis=0)))
    targets = torch.tensor(np.stack(targets), dtype=torch.float32)
    role = torch.tensor([r["role"] == "growth" for r in rows])
    weights = torch.where(role, 0.5 / role.sum(), 0.5 / (~role).sum())
    head = actor.model.phenotype_head
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=0.012, weight_decay=0.02)

    def objective():
        logits = actor.model(states)[0]
        return -(weights * (targets * logits.log_softmax(-1)).sum(-1)).sum()

    initial = float(objective().detach())
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        opt.step()
    final = float(objective().detach())
    assert np.isfinite(final) and final < initial
    changed = [k for k, v in actor.model.state_dict().items() if not torch.equal(v, before[k])]
    assert set(changed) == {"phenotype_head.weight", "phenotype_head.bias"}
    summary = dict(
        initial_loss=initial,
        final_loss=final,
        growth_states=int(role.sum()),
        inference_states=int((~role).sum()),
        constant_expert=constant,
    )
    path = directory / "visual_controller.pt"
    save_controller(
        path,
        model=actor.model,
        normalizer=actor.normalizer,
        mode=actor.mode,
        seed=8201,
        summary=summary,
    )
    write_json(
        directory / "fit.json",
        dict(
            **summary,
            changed=changed,
            constant=EXPERT_KINDS[constant].value,
            controller_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )
    print("Controlador visual entrenado", summary, flush=True)


def evaluate(bank):
    fit_info = json.loads((HERE / "fit.json").read_text())
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == fit_info["controller_sha256"]
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        parts = pools(labels)[1] if name == "cifar10" else partition(labels, classes)
        pixels, tokens, stats = image_tensors(images, parts[0], return_stats=True)
        y = torch.from_numpy(labels).cuda()
        for seed in TARGET_SEEDS:
            flow = stream(labels, classes, seed, parts=parts)
            for arm in ARMS:
                result = HERE / "results" / f"{name}_{seed}_{arm}.json"
                if result.exists():
                    continue
                if arm == "cnn":
                    life = Life(name, "cnn", seed, pixels, y, classes, flow, bank)
                else:
                    policy = arm if arm in ("fixed", "random_branch") else "joint"
                    life = VisualLife(name, policy, seed, pixels, tokens, y, classes, flow, bank)
                    if arm == "visual":
                        life.control = load_controller(FILE, torch.device("cpu"))
                    if arm == "constant":
                        life.control = ActionRecorder(life.control, fit_info["constant_expert"])
                row = life.execute(labels)
                if seed == TARGET_SEEDS.start and arm == "visual":
                    path = HERE / f"{name}_organism.pt"
                    torch.save(
                        dict(
                            weights=life.model.state_dict(),
                            kinds=[k.value for k in life.model.kinds],
                            counts=life.counts,
                            genome=life.genome,
                            previous=life.previous,
                            running=life.running,
                            descriptors=life.descriptors,
                            classes=classes,
                            channels=images.shape[1],
                            mean=stats[0],
                            sd=stats[1],
                            seed=seed,
                            controller_sha256=fit_info["controller_sha256"],
                        ),
                        path,
                    )
                row.update(arm=arm, train_hash=signature(parts[0]), train_n=len(parts[0]))
                write_json(result, row)
                print("Destino", name, seed, arm, round(row["top1"] * 100, 2), flush=True)
                del life
        del pixels, tokens, y


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("all", "source", "target"), default="all", nargs="?")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == SEAL["selected"]["JOINT_RL"]["sha256"]
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    if args.stage in ("all", "source"):
        collect(bank)
        fit()
    if args.stage in ("all", "target"):
        evaluate(bank)
