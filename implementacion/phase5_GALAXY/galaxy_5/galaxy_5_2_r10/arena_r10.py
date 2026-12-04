"""R10 scenes, hidden task rules, and the experience shared by every policy."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import arena
import run_r7
from arena_r9 import features, make
from fit_r7 import restore
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, save_checkpoint
from scenes import scenes
from streams import BLOCK, REPLAY, STEPS, Encounter, RULES
from training import Ensemble, evaluate

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
R9 = ROOT.parent / "galaxy_5_2_r9"
REGIMES = ("primary", "replica", "skew", "neighbors")
ORDERS = {
    "A": ((0,1,3,0,2,4,1,3,5,2,4,5), (1,3,0,1,4,2,5,0,3,4,2,5)),
    "B": ((3,1,0,4,0,5,2,3,1,2,4,5), (0,3,2,1,5,0,4,1,3,5,2,4)),
}
POOL = 64
LABELS = 16


def rng(*parts):
    return np.random.default_rng(derived_seed("GALAXY_5_2_R10_1", *parts))


def series(regime):
    return "B" if regime == "replica" else "A"


def spec(rid, order, split, regime):
    cohort = series(regime)
    gen = rng("plan", rid, order, cohort, split)
    tags = gen.permutation(6).tolist()
    rules = RULES[split][gen.choice(len(RULES[split]), 4, replace=False)].copy()
    rules ^= gen.integers(2, size=(4, 1), dtype=np.int8)
    if regime == "neighbors":
        for j in (0, 1):
            for bit in gen.permutation(8):
                variant = rules[j].copy()
                variant[bit] ^= 1
                if j == 0 or not np.array_equal(variant, rules[2]):
                    rules[j+2] = variant
                    break
    a, b = ("G", "S") if gen.integers(2) else ("S", "G")
    families = (a, b, b, "M", a, "M")
    origins = (0, 1, 0, 2, 1, 3)
    tasks = {tag: (family, rules[rule]) for tag, family, rule in zip(tags, families, origins, strict=True)}
    return [tags[i] for i in ORDERS[cohort][order]], tasks, dict(zip(tags, origins))


def observe(bank, family, patterns, gen):
    columns = []
    layout = ("G", "S", "G") if family == "M" else (family,)*3
    for j, k in enumerate(layout):
        values = bank[k]
        columns.append(values[(patterns >> j) & 1, gen.integers(values.shape[1], size=len(patterns))])
    return features(*columns)


def draw_pool(bank, family, gen, mode="uniform", forbidden=None):
    prob = np.full(8, 1/8)
    if mode == "skew":
        prob = np.full(8, .3/8)
        prob[gen.choice(8, 2, replace=False)] += .7/2
    elif mode == "missing":
        prob[forbidden] = 0
        prob /= prob.sum()
    elif mode != "uniform":
        raise ValueError(mode)
    cells = gen.choice(8, POOL, p=prob)
    return observe(bank, family, cells, gen), cells


def sensor_path(rid, role):
    return ART / "sensors" / role / (rid+".json")


def load_banks(rid, roles):
    banks = {}
    for role in roles:
        stored = load_checkpoint(sensor_path(rid, role), device=torch.device("cpu"))
        if (stored["id"], stored["role"]) != (rid, role):
            raise ValueError("incorrect reader or sample split")
        banks[role] = {key: stored[key].numpy() for key in ("G", "S")}
    return banks


def raw_scenes(rid, role):
    key = "R10_" + role
    return {"G": scenes(rid, key, "joint", 2, 128)[:2], "S": arena.episodes(rid, key, "SET", 2, 512)}


@torch.inference_mode()
def encode(group, origin, library, selection, roles, device):
    ids, _, sets, base = run_r7.parents(origin, group, library, selection, device)
    pending = [role for role in roles if any(not sensor_path(rid, role).is_file() for rid in ids)]
    if not pending:
        return
    grid = restore(run_r7.create(base, ids, "learned"), ids, origin, group, "learned")
    for role in pending:
        raw = [raw_scenes(rid, role) for rid in ids]
        records = [dict(id=rid, role=role) for rid in ids]
        for family, readers in (("G", grid), ("S", sets)):
            inputs = torch.stack([r[family][0] for r in raw]).to(device)
            logits = evaluate(Ensemble(readers, device), inputs, list(range(len(ids))))[0].cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite sensory response")
            for i, r in enumerate(raw):
                label = r[family][1]
                signal = ((logits[i,:,1] - logits[i,:,0]) * .5).tanh()
                records[i][family] = torch.stack([signal[label == k] for k in (0,1)])
        for rid, record in zip(ids, records, strict=True):
            if not sensor_path(rid, role).exists():
                save_checkpoint(sensor_path(rid, role), record)


@dataclass
class Visit:
    stream: Encounter
    pool_x: np.ndarray
    pool_y: np.ndarray


def visits(rid, order, split, regime, banks):
    cohort = series(regime)
    sequence, tasks, _ = spec(rid, order, split, regime)
    buckets, seen, result = {}, {}, []
    for t, task in enumerate(sequence):
        family, rule = tasks[task]
        pool, cells = draw_pool(banks[cohort+"_pool"], family, rng(rid, cohort, order, t, "pool"),
                                "skew" if regime == "skew" else "uniform")
        def sample(role, size):
            return make(banks[cohort+"_"+role], tasks[task], size, rng(rid, cohort, order, t, role))
        x, y = sample("current", STEPS*BLOCK)
        past = [(tag, a, b) for tag, rows in sorted(buckets.items()) for a, b in rows]
        if past:
            tags = np.array([tag for tag, _, _ in past])
            mx, my = np.stack([a for _, a, _ in past]), np.array([b for _, _, b in past])
            idx = rng(rid, cohort, order, t, "replay").integers(len(my), size=STEPS*REPLAY)
            rx, ry, rt = mx[idx], my[idx], tags[idx]
        else:
            mx, my, tags = np.empty((0,8)), np.empty(0), np.empty(0, dtype=int)
            rx, ry = sample("extra", STEPS*REPLAY)
            rt = np.full(len(ry), task)
        stream = Encounter(task, (np.empty((0,8)), np.empty(0)), x.reshape(STEPS,BLOCK,8),
                           y.reshape(STEPS,BLOCK), rx.reshape(STEPS,REPLAY,8), ry.reshape(STEPS,REPLAY),
                           rt.reshape(STEPS,REPLAY), (mx,my,tags))
        result.append(Visit(stream, pool, (2*rule[cells]-1).astype(float)))
        bucket = buckets.setdefault(task, [])
        n = seen.get(task, 0)
        gen = rng(rid, cohort, order, t, "reservoir")
        for a, b in zip(x, y, strict=True):
            n += 1
            k = n-1 if n<=8 else int(gen.integers(n))
            if k<8:
                if len(bucket)<8:
                    bucket.append((a.copy(), b))
                else:
                    bucket[k] = (a.copy(), b)
        seen[task] = n
    return result


def panel(rid, order, split, regime, bank, role, size=512):
    _, tasks, _ = spec(rid, order, split, regime)
    return {t: make(bank, s, size, rng(rid, series(regime), order, t, role)) for t,s in tasks.items()}
