"""Technical-only fixtures and performance; never imported in scientific workers."""

import time, subprocess, sys, json
import torch
from pathlib import Path
from galaxy35.common import initialize
from .common import TECH, ROOT, BASE, ART, seed, put, file_sha256
from .data import panel, fresh_root
from galaxy50.runtime import Organism, fingerprint, restore, assert_neutral_episode
from .training import fit


def benchmark(device):
    initialize()
    q = dict(id="G51_TECHNICAL_BENCHMARK", layout="SET", order=0, replica=-1)
    m = Organism(seed("bench"), q["layout"]).install("P", fresh_root(q, "P"), seed=3)
    m.install("Q1", fresh_root(q, "Q1"), seed=4)
    m.install("Q2", fresh_root(q, "Q2"), seed=5)
    m.add_task("B", "A")
    m.configure("replay", "B")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    r = fit(
        m,
        "B",
        panel(q, "B", "train"),
        {"A": panel(q, "A", "inner"), "B": panel(q, "B", "inner")},
        updates=128,
        stream=17,
        directory=TECH / "benchmark" / device,
        past={"A": panel(q, "A", "train")},
        q=q,
        device=device,
    )
    return dict(
        device=device,
        seconds=time.perf_counter() - start,
        fit_seconds=r["seconds"],
        max_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        updates=128,
    )


def history(label):
    from neurodev_galaxy2.durability import load_json

    records = []
    for phase in (
        "galaxy_4_5",
        "galaxy_4_6",
        "galaxy_4_6_r1",
        "galaxy_4_6_r2",
        "galaxy_4_6_r3",
        "galaxy_5/galaxy_5_0",
    ):
        root = BASE / phase
        mf = root / "auditor_artifacts/delivery_manifest.json"
        manifest = load_json(mf)
        for p, h in manifest["files"].items():
            path = root / Path(p)
            if file_sha256(path) != h:
                raise AssertionError("historical modification: " + str(path))
        records.append(
            dict(
                phase=phase, files=len(manifest["files"]), manifest_sha=file_sha256(mf)
            )
        )
    return put(
        TECH / ("historical_" + label + ".json"),
        dict(records=records, files=sum(r["files"] for r in records), verified=True),
    )


def smoke():
    from .isolation import command

    code = """
import copy,torch,json
from galaxy51.common import ART,seed,initialize_worker
from galaxy50.runtime import Organism,restore,fingerprint
from galaxy51.data import panel,fresh_root
from galaxy51.training import fit
initialize_worker('cpu')
q=dict(id='TECHNICAL_SANDBOX_ONLY',layout='GRID',order=0,replica=-1)
m=Organism(seed('sandbox'),q['layout']).install('P',fresh_root(q,'P'),seed=8)
m.add_task('B','A');m.configure('replay','B')
r=fit(m,'B',panel(q,'B','train'),{'B':panel(q,'B','inner')},updates=4,stream=16,
 directory=ART/'technical_sandbox',past={'A':panel(q,'A','train')},q=q,horizons=(4,))
clone,_=restore(ART/'technical_sandbox/checkpoint.json')
assert fingerprint(clone)==fingerprint(m)
print(json.dumps({'passed':True,'updates':r['updates'],'training_resume_dependencies_visible':True}))
"""
    r = subprocess.run(
        command(["-c", code]), text=True, capture_output=True, check=True
    )
    return put(TECH / "sandbox_smoke.json", json.loads(r.stdout))


def integration():
    from .isolation import command

    code = """
import json
from galaxy51 import common,training,factory,experiment,learning
from galaxy51.common import initialize_worker,put
initialize_worker('cpu')
root=common.ART/'technical_integration'
cfg=common.settings();cfg.update(probe_updates=8,commit_updates=16)
for mod in (common,training,factory,experiment,learning):
    if hasattr(mod,'ART'):mod.ART=root
    if hasattr(mod,'settings'):mod.settings=lambda:dict(cfg)
def design(split='EVAL'):
    return [dict(id='G51_TECH_INTEGRATION_'+split,layout='SET',order=0,replica=-1,split=split)]
learning.design=design
for split in ('TRAIN','CAL','EVAL'):
    q=design(split)[0]
    assert experiment.parent_job(q)['qualified']
    for task in ('B','C'):assert len(factory.pool(q,task)['menu'])==5
    if split!='EVAL':experiment.collection_job(q)
learning.fit_models();learning.calibrate()
for pol in common.POLICIES:
    r=experiment.policy_job((design()[0],pol))
    assert r['pass2_immutable'] and len(r['recoveries'])==3
    print(json.dumps(dict(policy=pol,passed=True,metrics_hidden=True)),flush=True)
put(root/'complete.json',dict(passed=True,technical_only=True))
"""
    r = subprocess.run(
        command(["-c", code]), text=True, capture_output=True, check=True
    )
    return put(TECH / "integration.json", dict(passed=True, output=r.stdout))


if __name__ == "__main__":
    action = sys.argv[1]
    if action in ("cpu", "cuda"):
        print(json.dumps(benchmark(action)))
    elif action == "smoke":
        print(smoke())
    elif action == "integration":
        print(integration())
    elif action.startswith("history"):
        print(history(action.split("_", 1)[1]))
