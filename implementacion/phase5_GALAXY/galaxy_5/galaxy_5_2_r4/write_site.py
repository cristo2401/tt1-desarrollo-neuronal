"""Secondary measurement immediately around the token reduction inside STATE_WRITE."""
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch

from campaign import best_view, check, digest, manifest, r3_integrity
from design import contexts
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from spatial import OUT, R3, ROOT, bank_model, correct, decode, fit_ridge, fresh, masks, policies, trained
from statistics_r4 import interval


STORE = ROOT / "write_artifacts"


def cases(q, device):
    selected = policies(q)["CONTEXT"]
    if selected != "-1":
        yield "selected", trained(q, int(selected), device)
    bank = load_json(R3/"banks"/(q["id"]+".json"))
    for i, t in enumerate(bank["triples"]):
        yield f"bank_{i:02d}", bank_model(q,t,device)


def locate(model):
    program = model.slots["Q1"].verified.physical_program
    writes = [n for n in program.nodes if n.op.name == "STATE_WRITE"]
    layout = {"state_shapes":[list(s.tensor_type.shape) for s in program.states]}
    if not writes:
        return dict(kind="no_write", **layout)
    if len(writes) != 1:
        return dict(kind="multiple_writes", **layout)
    write = writes[0]
    producer = next(n for n in program.nodes if n.name == write.inputs[0])
    if producer.op.name != "REDUCE_MEAN" or tuple(producer.attr("axes")) != (1,):
        return dict(kind=producer.op.name, **layout)
    return dict(kind="spatial_mean", source=producer.name, slot=write.attr("slot"), **layout)


def observe(model, site, x):
    block = model.slots["Q1"]
    forward = block._execute_node
    captured = []
    def tap(node, values, tokens, state):
        if node.name == site["source"]:
            captured.append(values[node.inputs[0]])
        return forward(node, values, tokens, state)
    with patch.object(block, "_execute_node", tap):
        _, state, _ = model(x[:,0], {})
    assert len(captured)==1
    tokens = captured[0]
    assert tokens.shape[1:] == (8,48)
    values = [v for group in state.values() for k,v in group.items() if k=="Q1/"+site["slot"]]
    assert len(values)==1 and torch.equal(values[0], tokens.mean(1))
    row, col = masks(x)
    return dict(tokens=tokens.flatten(1), mean=values[0],
                row=(tokens*row[:,None]).mean(1), col=(tokens*col[:,None]).mean(1))


def measure(q, stage, device):
    output = STORE/stage/(q["id"]+".json")
    if output.exists():
        load_json(output)
        return
    query = dict(q, id="WRITE_TAP_" + q["id"])
    fitting = stage=="cal"
    panels = {s:fresh(query,s,2,device) for s in (("fit","cal") if fitting else ("test",))}
    wpath = STORE/"readers"/output.name
    weights = {} if fitting else load_checkpoint(wpath,device=torch.device(device))
    prior = {} if fitting else load_json(STORE/"cal"/output.name)["values"]
    values = {}
    for name, model in cases(q,device):
        site = locate(model)
        v = dict(site=site)
        values[name] = v
        if site["kind"]!="spatial_mean":
            continue
        if fitting:
            x,y,_ = panels["fit"]
            weights[name] = {k:fit_ridge(f,y).cpu() for k,f in observe(model,site,x).items()}
        x,y,_ = panels[stage]
        scores = {k:correct(decode(f,weights[name][k].to(device)),y) for k,f in observe(model,site,x).items()}
        view = best_view(scores) if fitting else prior[name]["view"]
        v.update(scores=scores, n=len(y), view=view, spatial=scores[view])
    if fitting:
        save_checkpoint(wpath,weights)
    save_json(output,dict(query=q,values=values,panels={k:v[2] for k,v in panels.items()}))


def summarize():
    all_rows = [load_json(p) for p in sorted((STORE/"test").glob("*.json"))]
    assert len(all_rows)==24
    report = {}
    for group in ("bank","selected"):
        rows, entries = [], []
        counts = Counter()
        raw = []
        for row in all_rows:
            fitting = load_json(STORE/"cal"/(row["query"]["id"]+".json"))
            assert set(fitting["panels"].values()).isdisjoint(row["panels"].values())
            present = []
            for name, v in row["values"].items():
                if not name.startswith(group):
                    continue
                counts[v["site"]["kind"]] += 1
                if "scores" in v:
                    assert v["view"]==fitting["values"][name]["view"]
                    present.append({k:v["scores"][k]/v["n"] for k in ("mean","tokens")} |
                                   {"spatial":v["spatial"]/v["n"]})
            if present:
                rows.append(row)
                entries.append({k:np.mean([r[k] for r in present]) for k in present[0]})
                raw.extend(present)
        total = sum(counts.values())
        assert total == (288 if group=="bank" else 10)
        report[group] = dict(classification=dict(counts), recipients=len(rows),
            scores={k:interval(rows,[v[k] for v in entries]) for k in entries[0]},
            spatial_minus_mean=interval(rows,[v["spatial"]-v["mean"] for v in entries]),
            candidates_ge80={k:sum(v[k]>=.8 for v in raw) for k in entries[0]})
    save_json(STORE/"summary.json",report)
    print(report,flush=True)


@torch.inference_mode()
def run():
    device = load_json(OUT/"protocol.json")["device"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with worker_lock(STORE/".lock"):
        files = manifest([ROOT/"WRITE_SITE.md", ROOT/"write_site.py", OUT/"complete.json"])
        frozen = STORE/"protocol.json"
        if not frozen.exists():
            save_json(frozen,dict(files=files, main_sha=digest(OUT/"summary.json")))
        assert load_json(frozen)["files"]==files
        check(load_json(OUT/"complete.json")["files"])
        if (STORE/"complete.json").exists():
            check(load_json(STORE/"complete.json")["files"])
            print("Comprobación de escritura verificada.", flush=True)
            return
        for stage in ("cal","test"):
            if stage=="test":
                seal = STORE/"decisions.json"
                if not seal.exists():
                    assert len(list((STORE/"cal").glob("*.json")))==24
                    save_json(seal,dict(files=manifest(list((STORE/"cal").glob("*.json"))+list((STORE/"readers").glob("*")))))
                check(load_json(seal)["files"])
            for q in contexts("EVAL"):
                if q["layout"]=="GRID":
                    measure(q,stage,device)
            print("write", stage, flush=True)
        summarize()
        r3_integrity()
        check(files)
        check(load_json(STORE/"decisions.json")["files"])
        save_json(STORE/"complete.json",dict(files=manifest(p for p in STORE.rglob("*") if p.is_file() and p.name!=".lock")))


if __name__=="__main__":
    run()
