"""Exploratory out-of-sample replication with three learned functions and true novelty."""
import numpy as np
import torch

from active_r10 import METHODS, Committee, LabelOracle, acquire
from arena_r10 import ART, ROOT, draw_pool, raw_scenes, rng
from arena_r9 import make
from campaign_r8 import parallel, seal, tree
from experiment import verify
from live_r8 import readers_group
from metric_r9 import load_encoders
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from organism import accuracy
from pairs_r10 import PREFIX
from policy_r8 import quality
from stats_r8 import ci
from streams import EVAL_IDS, RULES, ancestry
from teach_r10 import fit_branch, load_nets

OUT = ROOT/"analysis"/"three_branches"
ROLES = ("trio_fit","trio_pool","trio_judge")


@torch.inference_mode()
def sensors():
    library,selection = ancestry()
    device = load_json(ART/"environment.json")["device"]
    for group in range(6):
        ids,readers = readers_group(group,library,selection,device)
        for rid,reader in zip(ids,readers,strict=True):
            for role in ROLES:
                path = OUT/"sensors"/role/(rid+".json")
                if path.exists():
                    load_checkpoint(path,device=torch.device("cpu"))
                    continue
                record = {}
                for k,(x,y) in raw_scenes(rid,role).items():
                    z = reader(k,x.to(device)).cpu()
                    assert torch.isfinite(z).all()
                    record[k] = torch.stack([z[y==v] for v in (0,1)])
                save_checkpoint(path,dict(id=rid,role=role,**record))


def recognize(scores,indices,y):
    eligible = [j for j in range(3) if np.array_equal(scores[indices,j]>0,y>0)]
    return max(eligible,key=lambda j:quality(scores[indices,j],y)) if eligible else -1


def generate(rid):
    path = OUT/"records"/(rid+".json")
    if path.exists():
        load_json(path)
        return rid
    banks = {}
    for role in ROLES:
        record = load_checkpoint(OUT/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
        assert record["id"]==rid and record["role"]==role
        banks[role] = {k:record[k].numpy() for k in ("G","S")}
    tables = np.concatenate((RULES["EVAL"],1-RULES["EVAL"]))
    enc, nets = load_encoders()["proto"], load_nets()
    alpha = load_json(ART/"selection.json")["exploration"]
    rows = []
    for rep in range(32):
        g = rng("three branches",rid,rep)
        a = tables[g.integers(len(tables))]
        left,right = g.choice(8,2,replace=False)
        b,c,new = a.copy(),a.copy(),a.copy()
        b[left] ^= 1
        c[right] ^= 1
        new[[left,right]] ^= 1
        stored = np.stack((a,b,c))[g.permutation(3)]
        weights = [fit_branch(banks["trio_fit"],family,rule,g)
                   for family,rule in zip(("G","S","M"),stored,strict=True)]
        competence = []
        for w,rule in zip(weights,stored,strict=True):
            x,y = make(banks["trio_judge"],("M",rule),256,g)
            competence.append(accuracy(x[:,1]+x@w,y))
        for mode in ("uniform","skew"):
            pool,cells = draw_pool(banks["trio_pool"],"M",g,mode)
            available = bool(left in cells and right in cells)
            committee = Committee(pool,weights,enc)
            all_outputs, traces = {}, {}
            for method in METHODS:
                decisions,indices = [],[]
                for rule in (*stored,new):
                    oracle = LabelOracle(2*rule[cells]-1)
                    support = acquire(committee,oracle.request,method,nets,alpha)
                    assert oracle.ordered==support.indices and len(set(oracle.ordered))==16
                    decisions.append([recognize(committee.scores,support.indices[:n],np.array(support.labels[:n])) for n in PREFIX])
                    indices.append(support.indices)
                if not available:
                    assert not np.all(np.array(decisions)==np.array([0,1,2,-1])[:,None],axis=0).any()
                all_outputs[method] = decisions
                if rep==0:
                    traces[method] = indices
            rows.append(dict(rep=rep,mode=mode,available=available,competence=competence,decisions=all_outputs,traces=traces))
    save_json(path,dict(rows=rows))
    return rid


def summarize():
    groups = [load_json(OUT/"records"/(rid+".json"))["rows"] for rid in EVAL_IDS]
    results = {}
    for mode in ("uniform","skew"):
        sample = [[r for r in group if r["mode"]==mode] for group in groups]
        table, contrasts = {}, {}
        for j,n in enumerate(PREFIX):
            methods = {}
            for m in METHODS:
                vectors = []
                for group in sample:
                    guesses = np.array([r["decisions"][m] for r in group])[:,:,j]
                    correct = guesses==np.array([0,1,2,-1])
                    vectors.append([correct.all(1).mean(),correct[:,:3].mean(),correct[:,3].mean()])
                methods[m] = np.asarray(vectors)
            metrics = ("all_four","known","novel")
            table[str(n)] = {m:{k:ci(v[:,i]) for i,k in enumerate(metrics)} for m,v in methods.items()}
            contrasts[str(n)] = {a+"-"+b:{k:ci((methods[a]-methods[b])[:,i]) for i,k in enumerate(metrics)}
                                  for a,b in (("learned","coverage"),("learned","uniform"),("prototype","direct_pair"),
                                              ("prototype","coverage"),("direct_pair","coverage"),("coverage","uniform"))}
        results[mode] = dict(table=table,contrasts=contrasts,n=sum(map(len,sample)),
                    competent=sum(min(r["competence"])>=.9 for group in sample for r in group),
                    available=sum(r["available"] for group in sample for r in group))
    comparison = results["uniform"]["contrasts"]
    criteria = {}
    for method,delta in (("learned-coverage",.03),("prototype-direct_pair",.02)):
        eff = comparison["8"][method]
        passes = dict(gain=eff["all_four"]["mean"]>=delta and eff["all_four"]["ci"][0]>0,
                      novelty=eff["novel"]["ci"][0]>=-.02)
        if method=="learned-coverage":
            passes["sixteen"] = comparison["16"][method]["all_four"]["ci"][0]>=-.01
        criteria[method] = passes
    save_json(OUT/"summary.json",dict(results=results,criteria=criteria))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with worker_lock(OUT/".lock"):
        verify(load_json(ART/"complete.json")["files"])
        seal(OUT/"protocol.json",[ROOT/"THREE_BRANCHES.md",ROOT/"triads_r10.py",ART/"complete.json"])
        if (OUT/"complete.json").exists():
            verify(load_json(OUT/"complete.json")["files"])
            return
        sensors()
        parallel(generate,EVAL_IDS)
        summarize()
        seal(OUT/"complete.json",tree(OUT))
        verify(load_json(OUT/"complete.json")["files"])
        print("Prueba de tres ramas verificada.")


if __name__=="__main__":
    main()
