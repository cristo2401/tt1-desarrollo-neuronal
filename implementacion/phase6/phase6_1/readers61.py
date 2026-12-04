"""Fresh readers. Only the judge stage can encode reserved judge examples."""
from functools import lru_cache

import numpy as np
import torch

from base61 import OUT, PANELS, ROOT, rng
from arena_r9 import features
from campaign_r8 import seal
from common53 import seed, check
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint, load_json, save_json, worker_lock
from sensor_entry53 import ReproducibleReader
from sensors53 import DOMAINS, NATIVE, dataset, summaries, UPDATES
from train_r12 import configure

SENS = OUT / "sensors"


def splits(k, y, old):
    groups = {key: [] for key in ("fit", "judge_principal", "judge_replica")}
    for c in range(len(NATIVE[k])):
        ids = old["fit"][y[old["fit"]] == c]
        ids = rng("raw split", k, c).permutation(ids)
        n = int(.15 * len(ids))
        assert n > 0
        for key, rows in (("fit", ids[2*n:]), ("judge_principal", ids[:n]), ("judge_replica", ids[n:2*n])):
            groups[key].extend(rows)
    for p in PANELS:
        groups["experience_" + p] = old[p]
        groups["recovery_" + p] = old["judge_" + p]
    groups = {name: np.sort(ids).astype(np.int64) for name, ids in groups.items()}
    all_ids = np.concatenate(list(groups.values()))
    assert len(np.unique(all_ids)) == len(all_ids)
    return groups


def pointer(kind, panel, life, k):
    return SENS / kind / f"{panel}_{life:03}_{k}.json"


def fit_model(x, y, panel, life, k, device):
    path = pointer("weights", panel, life, k)
    torch.manual_seed(seed("phase61-reader", panel, life, k))
    model = ReproducibleReader(DOMAINS[k], len(NATIVE[k])).to(device)
    if path.exists():
        model.load_state_dict(load_checkpoint(path, device=device)["state"])
        return model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    rows = [np.flatnonzero(y == c) for c in range(len(NATIVE[k]))]
    rnd = rng("reader batches", panel, life, k)
    labels = torch.as_tensor(y, device=device)
    for _ in range(UPDATES):
        cls = rnd.integers(len(rows), size=96)
        batch = np.empty(96, dtype=np.int64)
        for c, ix in enumerate(rows):
            use = cls == c
            batch[use] = rnd.choice(ix, int(use.sum()))
        loss = torch.nn.functional.cross_entropy(model(x[batch].float()), labels[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    save_checkpoint(path, {"state": {a: w.detach().cpu() for a, w in model.state_dict().items()},
                           "domain": DOMAINS[k], "life": life, "panel": panel, "updates": UPDATES})
    return model.eval()


def encode(n, private=False):
    device = torch.device(configure())
    roles = ("judge",) if private else ("experience", "recovery")
    stage = "judges" if private else "public"
    if private:
        check(OUT / "trajectories_seal.json")
    with worker_lock(SENS / ".sensors.lock"):
        inputs = [ROOT / s for s in ("PROTOCOL.md", "base61.py", "readers61.py")]
        from common53 import ROOT as g53
        inputs += [g53 / s for s in ("sensors53.py", "sensor_entry53.py")]
        from sensors53 import DATA
        inputs += [DATA / d / "manifest.json" for d in DOMAINS]
        seal(SENS / "design.json", inputs)
        end = SENS / f"{stage}_{n}.json"
        if end.exists():
            check(end)
            return
        targets = [SENS / "design.json"]
        if private:
            targets += [OUT / "trajectories_seal.json", SENS / f"public_{n}.json"]
        sizes = {}
        for k, domain in enumerate(DOMAINS):
            x, y, old = dataset(k)
            roles_by_id = splits(k, y, old)
            sizes[domain] = {a: len(b) for a, b in roles_by_id.items()}
            ids_fit = roles_by_id["fit"]
            train_x = x[ids_fit].to(device) if not private else None
            for p in PANELS:
                samples = {r: roles_by_id[r + "_" + p] for r in roles}
                inputs_x = {r: x[ix].to(device) for r, ix in samples.items()}
                for i in range(n):
                    weight = pointer("weights", p, i, k)
                    if private and not weight.is_file():
                        raise ValueError("An unfitted reader cannot access a judge")
                    paths = {r: pointer(r, p, i, k) for r in roles}
                    if not all(path.exists() for path in paths.values()):
                        model = fit_model(train_x, y[ids_fit], p, i, k, device)
                        for role, path in paths.items():
                            if not path.exists():
                                ix = samples[role]
                                save_checkpoint(path, {"prob": summaries(model, inputs_x[role]),
                                                       "ids": torch.tensor(ix), "y": torch.tensor(y[ix]),
                                                       "reader": f"{p}/{i}/{k}", "role": role})
                    for path in (weight, *paths.values()):
                        targets += [path, path.parent / load_json(path)["blob"]]
            print(stage, domain, n, device, flush=True)
        meta = SENS / f"{stage}_{n}_info.json"
        save_json(meta, {"device": str(device), "counts": sizes, "readers": 8*n,
                         "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None})
        seal(end, [*targets, meta])


@lru_cache(maxsize=3)
def bank(panel, life, role):
    result = []
    for k in range(4):
        item = load_checkpoint(pointer(role, panel, life, k), device=torch.device("cpu"))
        assert item["reader"] == f"{panel}/{life}/{k}" and item["role"] == role
        prob = item["prob"].numpy()
        code = 2 * ((np.arange(prob.shape[1])[:, None] >> np.arange(3)) & 1) - 1
        x = features(*(prob @ code).T)
        result.append((x, prob, item["y"].numpy(), item["ids"].numpy()))
    return result


if __name__ == "__main__":
    import argparse
    arg = argparse.ArgumentParser()
    arg.add_argument("--n", type=int, default=24)
    arg.add_argument("--private", action="store_true")
    options = arg.parse_args()
    encode(options.n, options.private)
