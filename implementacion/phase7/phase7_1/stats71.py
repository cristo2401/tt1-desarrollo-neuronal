"""All estimates reduce the paired seats to one observation per randomized life."""
import numpy as np
from base71 import OUT, PANELS, ARMS, load_json, save_json, bootstrap, ci
from game71 import points
from world71 import CUTS, RETURN, HELD, seed


def score(diff, pairs):
    return float(points(np.asarray(diff[:2*pairs])).mean())


def gain(curve):
    return float(np.trapezoid(curve, CUTS) / CUTS[-1] - curve[0])


def measures(row, pairs):
    def s(x): return score(x,pairs)
    out = {}
    for arm, raw in row["arms"].items():
        b = raw["B"]
        levels = [s(b[str(t)]["B"]) for t in CUTS]
        for t,v in zip(CUTS,levels,strict=True):
            out[f"{arm}/B{t}"] = v
        out[f"{arm}/gain"] = gain(levels)
        out[f"{arm}/Apre"] = s(b["0"]["A"])
        out[f"{arm}/Apost"] = s(b["32"]["A"])
        out[f"{arm}/ret"] = s(b["32"]["A"])-s(b["0"]["A"])
        out[f"{arm}/C32"] = s(b["32"]["C"])
        recovered = []
        for t in RETURN:
            v = s(raw["recovery"][str(t)])
            out[f"{arm}/R{t}"] = v
            if v >= out[f"{arm}/Apre"]-3:
                recovered.append(t)
        out[f"{arm}/n_rec"] = min(recovered, default=16)
        out[f"{arm}/recovered"] = 100.*bool(recovered)
        for name in (*HELD, "B_pilares", *(h+"_pilares" for h in HELD)):
            if name in b["32"]:
                out[f"{arm}/{name}"] = s(b["32"][name])
    out["primario"] = out["dinamico/gain"] - out["congelado/gain"]
    out["estructura"] = out["dinamico/gain"] - out["anatomia/gain"]
    out["vs_banco_ganancia"] = out["dinamico/gain"]-out["banco/gain"]
    out["vs_banco_final"] = out["dinamico/B32"]-out["banco/B32"]
    out["B_espec"] = out["dinamico/B32"]-out["expuesto_C/B32"]
    out["C_espec"] = out["expuesto_C/C32"]-out["dinamico/C32"]
    out["espec"] = (out["B_espec"] + out["C_espec"])/2
    out["Aeducacion"] = s(row["education"]["dinamico"]["A"])
    out["Aadquirido"] = out["dinamico/Apre"] - out["Aeducacion"]
    for k,v in row["reference"].items():
        out["recolector/"+k] = s(v)
    out["vs_recolector"] = out["dinamico/B32"]-out["recolector/B"]
    return out


def sample(panel, n):
    return [load_json(OUT/"vidas"/panel/f"{i:03d}"/"juicio.json") for i in range(n)]


def sizing():
    rows = sample("piloto",8)
    options = []
    # Resample entire pilot lives under centered +3 or +5, independently for two new panels.
    # t critical with pilot variance floor avoids claiming perfect precision from eight lives.
    from scipy.stats import t
    for pairs in (16,32):
        x = np.array([measures(r,pairs)["primario"] for r in rows])
        sd = max(2., float(x.std(ddof=1)))
        for n in (24,40,64,80,96,120,160):
            rng = np.random.default_rng(seed("precision", pairs,n))
            centered = x - x.mean()
            simulated = rng.choice(centered,(2,10000,n))
            means = simulated.mean(2)
            se = np.maximum(simulated.std(2,ddof=1),2.)/np.sqrt(n)
            crit = float(t.ppf(.975,n-1))
            def prob(effect, material):
                ok = means + effect > crit * se
                if material:
                    ok &= means+effect >= 3
                return float(ok.all(0).mean())
            options.append(dict(pairs=pairs,n=n,sd=sd,dual_sign=prob(3,False),
                                dual_material_at3=prob(3,True),dual_material_at5=prob(5,True),
                                experience_cost=n*(264+2*pairs*80)))
    eligible = [v for v in options if v["dual_sign"] >= .80]
    chosen = min(eligible,key=lambda d:(d["experience_cost"],d["n"])) if eligible else max(options,key=lambda d:(d["dual_sign"],-d["experience_cost"]))
    return dict(chosen=chosen,eligible=bool(eligible), grid=options)


def panel_stats(panel, n, pairs):
    rows = sample(panel,n)
    derived = [measures(r,pairs) for r in rows]
    for row, m in zip(rows,derived,strict=True):
        folder = OUT/"vidas"/panel/f"{row['life']:03d}"/"bloques"
        timings = {}
        for arm in ("dinamico","anatomia","banco"):
            times = [load_json(folder/f"{arm}_B_{e:02d}.json")["seconds"]["cpu"] for e in range(0,32,4)]
            timings[arm] = np.r_[0,np.cumsum(times)][np.array(CUTS)//4]
            m[arm+"/cpu_B"] = sum(times)
        for name in ("anatomia","banco"):
            budget = min(timings["dinamico"][-1],timings[name][-1])
            def at(arm):
                curve = [m[f"{arm}/B{cut}"] for cut in CUTS]
                return np.interp(budget,timings[arm],curve)
            m["igual_cpu/"+name] = float(at("dinamico") - at(name))
    draws = bootstrap(panel,n)
    estimates = {k:ci([m[k] for m in derived],draws) for k in derived[0]}
    groups = {}
    for key, values in (("B",[r["roster"]["B"] for r in rows]), ("A",[r["roster"]["A"] for r in rows]),
                        ("cap",[str(r["cap"]) for r in rows])):
        groups[key] = {}
        for v in sorted(set(values)):
            indices = [i for i,w in enumerate(values) if w == v]
            b = bootstrap(panel+key+v,len(indices))
            groups[key][v] = {k:ci([derived[i][k] for i in indices],b) for k in ("primario","dinamico/ret","espec","vs_recolector")}
            groups[key][v]["n"] = len(indices)
    by_family = {}
    for fam in ("patrulla", "ronda"):
        ids = [i for i,r in enumerate(rows) if r["roster"]["A"].startswith(fam)]
        by_family[fam] = ci([derived[i]["dinamico/ret"] for i in ids], bootstrap(panel+fam,len(ids)))
    equal = all(np.array_equal(raw["arms"]["congelado"]["B"]["0"]["B"], raw["arms"]["congelado"]["B"]["32"]["B"]) for raw in rows)
    if not equal or any(abs(v["congelado/gain"])>1e-10 for v in derived):
        raise AssertionError("el congelado no es invariante")
    gates = dict(adapts=estimates["primario"]["mean"]>=3 and estimates["primario"]["lo"]>0,
                 retains=estimates["dinamico/ret"]["lo"]>-3, specific=estimates["espec"]["lo"]>0,
                 beyond_collector=estimates["vs_recolector"]["lo"]>0)
    anchor = [i for i,v in enumerate(derived) if v["dinamico/Apre"] >= 50 and v["Aadquirido"] >= 10]
    anchor_stats = {k:ci([derived[i][k] for i in anchor], bootstrap(panel+"ancla",len(anchor)))
                    for k in ("dinamico/ret","dinamico/Apre","dinamico/Apost","dinamico/n_rec","dinamico/recovered")} if anchor else {}
    return dict(n=n, pairs=pairs, gates=gates,anchor=dict(n=len(anchor),values=anchor_stats), estimates=estimates, strata=groups, retention_family=by_family,
                lives=[dict(life=r["life"],cap=r["cap"],roster=r["roster"], values=m) for r,m in zip(rows,derived,strict=True)])
