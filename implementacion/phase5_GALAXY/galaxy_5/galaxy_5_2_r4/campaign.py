"""Freeze inputs, fit diagnostic readers, seal decisions, then evaluate new pairs."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform
import time

import torch

from design import contexts
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from spatial import (OUT, R3, ROOT, VIEWS, fit_ridge, fresh, models, policies, score,
                     trace, write_intervention)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def manifest(paths):
    return {str(p): digest(p) for p in sorted(paths)}


def check(mapping):
    for path, expected in mapping.items():
        if digest(path) != expected:
            raise ValueError(f"Altered file: {path}")


def r3_integrity():
    path = R3 / "delivery.json"
    assert digest(path) == load_json(R3/"complete.json")["delivery_sha"]
    files = load_json(path)["files"]
    check(files)
    sources = load_json(R3/"protocol_seal.json")
    check(sources["files"])
    check(sources["dependencies"])
    return len(files)


def nodes(q, splits, device):
    return {(split, delay): fresh(q, split, delay, device) for split in splits for delay in (1, 2, 4)}


def key(sid, mode, delay):
    return f"{sid}/{mode}/{delay}"


def best_view(values):
    return max(VIEWS, key=lambda name: values[name])


def select_bank(cal, views):
    chosen = {}
    for mode in ("natural", "aligned", "orthogonal"):
        for reading in ("mean", "spatial"):
            order = ["-1"] + [f"bank_{i:02d}" for i in range(12)]
            def quality(sid):
                if sid == "-1":
                    return .5
                code = key(sid, mode, 2)
                view = "mean" if reading == "mean" else views[code]
                return cal[code][view]/cal[code]["n"]
            chosen[f"{mode}/{reading}"] = max(order, key=quality)
    return chosen


def run_context(q, stage, device):
    fitting = stage == "cal"
    target = OUT/stage/(q["id"]+".json")
    if target.exists():
        load_json(target)
        return
    start = time.perf_counter()
    panels = nodes(q, ("fit", "cal") if fitting else ("test",), device)
    checkpoint = OUT/"readers"/(q["id"]+".json")
    readers = {} if fitting else load_checkpoint(checkpoint, device=torch.device(device))
    cal = {} if fitting else load_json(OUT/"cal"/target.name)
    values, views = {}, {}
    for sid, model, modes, delays in models(q, device):
        for mode in modes:
            for delay in delays:
                code = key(sid, mode, delay)
                if fitting:
                    x, y, _ = panels["fit", delay]
                    f, _, _ = trace(model, write_intervention(x, q, mode), gru=sid=="gru")
                    weights = {k: fit_ridge(v, y) for k, v in f.items()}
                    readers[code] = {k: v.cpu() for k, v in weights.items()}
                else:
                    weights = readers[code]
                x, y, _ = panels[stage, delay]
                f, native, interventions = trace(model, write_intervention(x, q, mode), gru=sid=="gru",
                                                guard=not fitting and not sid.startswith("bank_"))
                values[code] = score(f, y, weights, native, interventions)
                if sid != "gru":
                    view = best_view(values[code]) if fitting else cal["views"][code]
                    views[code] = view
                    values[code]["spatial"] = values[code][view]
                if not fitting and mode == "natural" and delay == 2 and not sid.startswith("bank_"):
                    erased = write_intervention(x, q, "erase")
                    assert torch.equal(erased[::2], erased[1::2])
                    erased_features, erased_logits, _ = trace(model, erased, gru=sid=="gru")
                    assert torch.equal(erased_logits[::2], erased_logits[1::2])
                    assert all(torch.equal(v[::2], v[1::2]) for v in erased_features.values())
    bank = {}
    if fitting:
        save_checkpoint(checkpoint, readers)
        if q["layout"] == "GRID":
            bank = select_bank(values, views)
    elif q["layout"] == "GRID":
        bank = cal["bank_choice"]
    output = dict(query=q, policies=policies(q), values=values, views=views, bank_choice=bank,
                  panels={f"{s}/{d}": p[2] for (s,d),p in panels.items()}, seconds=time.perf_counter()-start)
    save_json(target, output)


@torch.inference_mode()
def run(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    with worker_lock(OUT/".lock"):
        upstream = r3_integrity()
        files = manifest([ROOT/n for n in ("PROTOCOL.md","campaign.py","spatial.py","statistics_r4.py","run.sh")]
                         + [R3/"delivery.json", R3/"protocol_seal.json"])
        seal = OUT/"protocol.json"
        if not seal.exists():
            save_json(seal, dict(files=files, device=device, torch=str(torch.__version__), python=platform.python_version(),
                                 gpu=torch.cuda.get_device_name(0) if device=="cuda" else None, r3_files=upstream))
        cfg = load_json(seal)
        assert cfg["files"] == files and cfg["device"] == device
        if (OUT/"complete.json").exists():
            check(load_json(OUT/"complete.json")["files"])
            print("Entrega verificada.", flush=True)
            return
        for stage in ("cal", "test"):
            if stage == "test":
                decisions = OUT/"decisions.json"
                if not decisions.exists():
                    paths = list((OUT/"cal").glob("*.json")) + list((OUT/"readers").glob("*"))
                    assert len(list((OUT/"cal").glob("*.json"))) == 48
                    save_json(decisions, dict(files=manifest(paths)))
                check(load_json(decisions)["files"])
            for i, q in enumerate(contexts("EVAL"), 1):
                run_context(q, stage, device)
                if i%4 == 0:
                    print(stage, i, "/ 48", flush=True)
        from statistics_r4 import summarize
        summarize()
        check(files)
        check(load_json(OUT/"decisions.json")["files"])
        assert r3_integrity() == upstream
        targets = [p for p in OUT.rglob("*") if p.is_file() and p.name not in (".lock","complete.json")]
        save_json(OUT/"complete.json", dict(files=manifest(targets), r3_verified=upstream))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    run(parser.parse_args().device)
