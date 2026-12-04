"""Accessible data, disjoint balanced probes and the four-visit prefix."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from life53 import CAPS, curriculum, example_roles, inputs, rules
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed
from sensors53 import ARITY, DOMAINS, NATIVE, banks
from lesions import require


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
MOMENTS = ("return", "retained")
MODES = ("fixed", "free")
THRESHOLD = .10


def random_stream(*keys):
    return np.random.default_rng(derived_seed("TT1-Phase6.0", *keys))


def eligible(value, threshold):
    return value + 1e-12 >= threshold


def case_id(moment, capacity, task):
    return f"{moment}_{capacity}_{task}"


def unit_path(group, panel, life):
    return OUT / group / f"{panel}_{life:02}.json"


@dataclass(frozen=True)
class Probe:
    x: np.ndarray
    y: np.ndarray
    ids: np.ndarray


@dataclass
class PublicData:
    bank: list
    parts: dict
    mapping: list
    priors: list
    signatures: dict
    probes: list
    split_audit: list


def build_public(panel, life):
    bank = banks(panel, life, "public")
    parts = example_roles(bank, panel, life)
    mapping, priors = rules(panel, life)
    signatures = {}
    for t, task in enumerate(curriculum(panel, life)[1]):
        _, _, signature = inputs(bank, parts, panel, life, 1, t, task, mapping, priors)
        signatures[task] = signature
    probes = []
    audit = []
    for k, (x, _, native, ids) in enumerate(bank):
        groups = [[], []]
        for c in range(len(NATIVE[k])):
            reservoir = random_stream("diagnostic", panel, life, k, c).permutation(parts[k, c, 2])
            first, second = np.array_split(reservoir, 2)
            groups[0].extend(first)
            groups[1].extend(second)
        first_role = np.concatenate([parts[k, c, 0] for c in range(len(NATIVE[k]))])
        signature_role = np.concatenate([parts[k, c, 1] for c in range(len(NATIVE[k]))])
        all_ids = np.concatenate([ids[first_role], ids[signature_role], ids[groups[0]], ids[groups[1]]])
        require(len(set(all_ids.tolist())) == len(all_ids) == len(ids), "Overlapping or missing public IDs")
        audit.append({"domain": DOMAINS[k], "role_sizes": [len(first_role), len(signature_role), *map(len, groups)],
                      "public_ids_sha": canonical_sha256(sorted(all_ids.tolist()))})
        for task in (2 * k, 2 * k + 1):
            y = mapping[task][native]
            pair = []
            for role, group in enumerate(groups):
                pool = np.asarray(group)
                classes = [pool[y[pool] == c] for c in range(ARITY[k])]
                n = min(32, min(map(len, classes)))
                require(n > 0, "Empty class in a public probe")
                rnd = random_stream("balance", panel, life, task, role)
                chosen = np.concatenate([rnd.permutation(c)[:n] for c in classes])
                pair.append(Probe(x[chosen], y[chosen], ids[chosen]))
            probes.append(pair)
    return PublicData(bank, parts, mapping, priors, signatures, probes, audit)


def four_visits(data, panel, life, task):
    rand = random_stream("curriculum", panel, life, task)
    d1, d2 = rand.choice([k for k in range(4) if k != task // 2], 2, replace=False)
    tasks = [task, int(2 * d1 + rand.integers(2)), int(2 * d2 + rand.integers(2)), task]
    visits = [inputs(data.bank, data.parts, panel, life, 0, 1000 + 4 * task + step, t,
                     data.mapping, data.priors) for step, t in enumerate(tasks)]
    return visits
