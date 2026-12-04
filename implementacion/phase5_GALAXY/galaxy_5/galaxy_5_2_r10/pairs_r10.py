"""Two functional branches, one hidden request, two opposite assignments to the same public pool."""
import numpy as np

from active_r10 import METHODS, Committee, LabelOracle, acquire
from arena_r10 import ART, draw_pool, load_banks, rng
from arena_r9 import make
from metric_r9 import load_encoders
from neurodev_galaxy2.durability import load_json, save_json
from organism import accuracy
from policy_r8 import quality
from streams import RULES
from teach_r10 import fit_branch, load_nets

PAIR_ROLES = ("pair_fit","pair_pool","pair_judge")
PREFIX = (4,8,12,16)


def recognize(scores, indices, labels):
    return max(range(2),key=lambda j:(accuracy(scores[indices,j],labels),quality(scores[indices,j],labels)))


def pair_worker(rid):
    path = ART/"pairs"/(rid+".json")
    if path.exists():
        load_json(path)
        return rid
    nets, enc = load_nets(), load_encoders()["proto"]
    alpha = load_json(ART/"selection.json")["exploration"]
    banks = load_banks(rid,PAIR_ROLES)
    tables = np.concatenate((RULES["EVAL"],1-RULES["EVAL"]))
    rows = []
    for distance in (1,4):
        for rep in range(32):
            gen = rng("pairs",rid,distance,rep)
            a = tables[gen.integers(len(tables))]
            if distance==1:
                forbidden = int(gen.integers(8))
                b = a.copy()
                b[forbidden] ^= 1
            else:
                choices = tables[(tables!=a).sum(1)==4]
                b = choices[gen.integers(len(choices))]
                forbidden = None
            rules = (b,a) if rep%2 else (a,b)
            weights = [fit_branch(banks["pair_fit"], family,rule,gen)
                       for family,rule in zip(("G","S"),rules,strict=True)]
            competence = []
            for w,rule in zip(weights,rules,strict=True):
                x,y = make(banks["pair_judge"],("M",rule),256,gen)
                competence.append(accuracy(x[:,1]+x@w,y))
            regimes = ("uniform","skew","missing") if distance==1 else ("uniform","skew")
            for mode in regimes:
                x,cells = draw_pool(banks["pair_pool"],"M",gen,mode,forbidden)
                committee = Committee(x,weights,enc)
                distinct = a[cells]!=b[cells]
                record = {}
                for method in METHODS:
                    histories = []
                    for rule in rules:
                        oracle = LabelOracle(2*rule[cells]-1)
                        chosen = acquire(committee,oracle.request,method,nets,alpha)
                        assert oracle.ordered==chosen.indices and len(oracle.ordered)==16
                        histories.append(chosen)
                    if not distinct.any():
                        assert histories[0]==histories[1]
                    hits, witnessed = [], []
                    for n in PREFIX:
                        decisions = [recognize(committee.scores,h.indices[:n],np.asarray(h.labels[:n])) for h in histories]
                        hits.append(decisions==[0,1])
                        witnessed.append(all(distinct[h.indices[:n]].any() for h in histories))
                        if not witnessed[-1]:
                            # Until a differing label is obtained the two deterministic histories must coincide.
                            assert histories[0].indices[:n]==histories[1].indices[:n] and not hits[-1]
                    record[method] = dict(both=hits,informative=witnessed)
                rows.append(dict(distance=distance,rep=rep,mode=mode,pool_informative=int(distinct.sum()),
                                 competence=competence,methods=record))
    save_json(path,dict(pairs=rows))
    return rid
