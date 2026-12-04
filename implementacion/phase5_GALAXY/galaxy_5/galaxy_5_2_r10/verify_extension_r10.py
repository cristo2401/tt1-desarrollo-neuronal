"""Independently check the four-way counts and inspect the two numerical query discrepancies."""
import numpy as np
import torch

from active_r10 import Committee, LabelOracle, METHODS, acquire, observed_cells
from arena_r10 import ART, ROOT, draw_pool, load_banks, raw_scenes, rng, spec, visits
from arena_r9 import make
from campaign_r8 import seal
from experiment import verify
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_json
from organism import Action, Organism
from organism_r10 import ActiveDevelopmentController
from run_r10 import public_roles
from stats_r8 import ci
from streams import EVAL_IDS, RULES, ancestry
from teach_r10 import fit_branch
from triads_r10 import OUT, PREFIX, ROLES


def independent_decision(scores,indices,labels):
    trials = scores[indices].T
    eligible = np.flatnonzero(((trials>0)==(labels>0)).all(1))
    if not len(eligible):
        return -1
    mse = np.minimum((trials[eligible]-labels)**2,4).mean(1)
    return int(eligible[np.argmin(mse)])


def check_triads(policy):
    tables = np.vstack((RULES["EVAL"],1-RULES["EVAL"]))
    summaries = load_json(OUT/"summary.json")["results"]
    pooled = {mode:[] for mode in ("uniform","skew")}
    decisions = histories = 0
    for rid in EVAL_IDS:
        record = load_json(OUT/"records"/(rid+".json"))["rows"]
        for mode in pooled:
            rows = [r for r in record if r["mode"]==mode]
            hit = {}
            for m in METHODS:
                a = np.array([r["decisions"][m] for r in rows])
                correct = a == np.array([0,1,2,-1])[None,:,None]
                hit[m] = correct.all(1).mean(0)
                decisions += a.size
            pooled[mode].append(hit)
        banks = {}
        for role in ROLES:
            saved = load_checkpoint(OUT/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
            banks[role] = {k:saved[k].numpy() for k in ("G","S")}
        gen = rng("three branches",rid,0)
        rule = tables[gen.integers(len(tables))]
        left,right = gen.choice(8,2,replace=False)
        variants = np.tile(rule,(4,1))
        variants[1,left] ^= 1
        variants[2,right] ^= 1
        variants[3,[left,right]] ^= 1
        ordered = np.vstack((variants[:3][gen.permutation(3)],variants[3]))
        weights = [fit_branch(banks["trio_fit"],family,y,gen) for family,y in zip(("G","S","M"),ordered[:3],strict=True)]
        for y in ordered[:3]:
            make(banks["trio_judge"],("M",y),256,gen)
        for mode in ("uniform","skew"):
            source = next(r for r in record if r["rep"]==0 and r["mode"]==mode)
            x,cells = draw_pool(banks["trio_pool"],"M",gen,mode)
            c = Committee(x,weights,policy.encoders)
            for m in METHODS:
                for j,y in enumerate(ordered):
                    oracle = LabelOracle(2*y[cells]-1)
                    chosen = acquire(c,oracle.request,m,policy.nets,policy.exploration)
                    assert chosen.indices==source["traces"][m][j]
                    for k,n in enumerate(PREFIX):
                        ix = chosen.indices[:n]
                        guess = independent_decision(c.scores,ix,2*y[cells[ix]]-1)
                        assert guess==source["decisions"][m][j][k]
                    histories += 1
    for mode,readers in pooled.items():
        for m in METHODS:
            for j,n in enumerate(PREFIX):
                calc = ci([r[m][j] for r in readers])
                stored = summaries[mode]["table"][str(n)][m]["all_four"]
                np.testing.assert_allclose([calc["mean"],*calc["ci"]],[stored["mean"],*stored["ci"]],atol=1e-14,rtol=0)
    return dict(prefix_predictions=decisions,regenerated_histories=histories)


@torch.inference_mode()
def raw_differences(policy):
    audit = load_json(ROOT/"analysis/verification.json")["raw"]
    device = load_json(ART/"environment.json")["device"]
    champion = load_json(ART/"selection.json")["candidate"]
    library,selected = ancestry()
    changes = []
    for case in (r for r in audit if r["different_indices"]):
        rid,regime = case["rid"],case["panel"]
        c = "A" if regime=="primary" else "B"
        group = EVAL_IDS.index(rid)//4
        ids,readers = readers_group(group,library,selected,device)
        reader = readers[ids.index(rid)]
        raw = {}
        for k,(x,y) in raw_scenes(rid,c+"_pool").items():
            z = reader(k,x.to(device)).cpu().numpy()
            raw[k] = np.stack([z[y.numpy()==s] for s in (0,1)])
        env = visits(rid,0,"EVAL",regime,load_banks(rid,public_roles(c)))
        tasks = spec(rid,0,"EVAL",regime)[1]
        records = load_json(ART/"decisions"/f"{rid}_{regime}_0_2.json")["arms"][champion]["stages"]
        state = Organism(2,"dynamic")
        for t,(v,s) in enumerate(zip(env,records,strict=True)):
            task = v.stream.task
            family,y = tasks[task]
            x,cells = draw_pool(raw,family,rng(rid,c,0,t,"pool"))
            oracle = LabelOracle(2*y[cells]-1)
            a,h = policy.propose(state,t,task,v.stream.memory,x,oracle.request,champion)
            if h.indices!=s["indices"]:
                old,new = np.array(s["indices"]),np.array(h.indices)
                different = old!=new
                changes.append(dict(reader=rid,panel=regime,visit=t,differing_positions=np.flatnonzero(different).tolist(),
                               from_indices=old[different].tolist(),to_indices=new[different].tolist(),
                               same_set=set(new)==set(old),same_observed_cells=np.array_equal(observed_cells(x[new]),observed_cells(v.pool_x[old])),
                               same_labels=h.labels==s["labels"],same_action=(a==Action(**s["action"])),
                               max_input_error=float(np.max(np.abs(x-v.pool_x)))))
            state = Organism.restore(s["post"])
    assert len(changes)==sum(r["different_indices"] for r in audit)
    return changes


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify(load_json(OUT/"complete.json")["files"])
    verify(load_json(ROOT/"analysis/verification_seal.json")["files"])
    policy = ActiveDevelopmentController.load()
    summary = dict(three_branches=check_triads(policy),precision=raw_differences(policy))
    path = ROOT/"analysis/extension_verification.json"
    save_json(path,summary)
    seal(ROOT/"analysis/extension_verification_seal.json",
         [path,ROOT/"verify_extension_r10.py",OUT/"complete.json",ROOT/"analysis/verification_seal.json"])
    print(summary)


if __name__=="__main__":
    main()
