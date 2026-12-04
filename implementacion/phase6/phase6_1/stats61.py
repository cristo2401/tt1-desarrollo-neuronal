"""Frozen contrasts, calibration choice, and inference over independent reader lives."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t, spearmanr

from base61 import BUDGETS, PANELS, OUT, ROOT, rng, unit
from campaign_r8 import seal
from common53 import check
from engram61 import LEARNED, CONVENTIONAL, resources
from experiment import sha
from neurodev_galaxy2.durability import load_json, save_json
from recover61 import MENU
from sensors53 import ARITY, DOMAINS
from workflow61 import pairs


def arm_name(j):
    name, budget = MENU[j]
    return f"{name}_{budget}"


@dataclass
class Results:
    rows: list
    lives: np.ndarray
    values: dict

    def where(self, moment, domain=None, capacity=None):
        return np.array([r["moment"] == moment and (domain is None or r["task"]//2 == domain)
                         and (capacity is None or r["capacity"] == capacity) for r in self.rows])

    def means(self, field, mask):
        return life_means(self.lives[mask], self.values[field][mask])


def life_means(lives, values):
    return np.stack([values[lives == i].mean(0) for i in np.unique(lives)])


def hit(curve, target):
    reached = curve + 1e-12 >= target
    any_hit = reached.any(-1)
    return np.where(any_hit, reached.argmax(-1)*16, 192), any_hit


def gather(jobs, historical):
    all_rows, life_ids, arrays = [], [], {}
    for index,(p,i) in enumerate(jobs):
        tr = unit("cal_trajectories" if historical else "trajectories",p,i)
        sc = unit("cal_scores" if historical else "scores",p,i)
        metadata = load_json(tr)
        records = metadata["cases"]
        if not records:
            continue
        assert load_json(sc)["trajectory_sha"] == metadata["array_sha"]
        with np.load(sc.with_suffix(".npz")) as g, np.load(tr.with_suffix(".npz")) as raw:
            a, d, before, lesion, world = (g[k] for k in ("a","d","before","lesion","world"))
            n = len(records)
            tasks = np.array([r["task"] for r in records])
            prior = before[np.arange(n),tasks]
            injured = lesion[np.arange(n),tasks]
            chance = 1/np.array([ARITY[t//2] for t in tasks])
            cost,reached = hit(a,(prior-.02)[:,None,None])
            dc,dr = hit(d,(chance+.20)[:,None,None])
            other = np.arange(8)[None,:] != tasks[:,None]
            diff = world[:,:,-1,:] - before[:,None,:]
            masked = np.where(other[:,None,:],diff,0)
            vals = dict(cost=cost, hit=reached, instant=a[...,0]+1e-12 >= (prior-.02)[:,None],
                        dcost=dc, dhit=dr, dcurve=d, curve=a,
                        collateral=masked.sum(-1)/7, worst=np.where(other[:,None,:],diff,np.inf).min(-1),
                        fidelity=raw["fidelity"], spectra=raw["spectra"], lengths=raw["lengths"],
                        prior=prior, injured=injured,
                        verified=(prior+1e-12 >= chance+.1) & (prior-injured+1e-12 >= .1))
            for field,value in vals.items():
                arrays.setdefault(field,[]).append(value)
        all_rows.extend(records)
        life_ids.extend([index]*n)
    return Results(all_rows, np.asarray(life_ids), {k:np.concatenate(v) for k,v in arrays.items()})


def calibration():
    check(OUT/"cal_scores_seal.json")
    end = OUT/"choice_seal.json"
    if end.exists():
        check(end)
        return
    data = gather(pairs(0, True),True)
    mask = data.where("return")
    c, o = (data.means(k,mask) for k in ("cost","collateral"))
    score, collateral = c.mean(0), o.mean(0)
    exact = MENU.index(("direct",128))
    def rank(j):
        # Discrete costs can tie. Ignore numerical noise below 1e-12 on the retention tie-break.
        return round(float(score[j]),12),-round(float(collateral[j]),12),arm_name(j)
    frontier = []
    for b in BUDGETS:
        learned = min((MENU.index((a,b)) for a in LEARNED),key=rank)
        conventional = min((MENU.index((a,b)) for a in CONVENTIONAL),key=rank)
        frontier.append({"bytes":b,"learned":learned,"conventional":conventional,
                         "learned_cost":float(score[learned]),"conventional_cost":float(score[conventional]),
                         "learned_collateral":float(collateral[learned]),"exact_cost":float(score[exact]),
                         "within_archive": bool(score[learned] <= score[exact]+16 and collateral[learned] >= collateral[exact]-.02)})
    winner = next((r for r in frontier if r["within_archive"]),None)
    if winner is None:
        winner = min(frontier,key=lambda r:(r["learned_cost"],r["bytes"]))
    chosen, conventional = winner["learned"],winner["conventional"]
    power = []
    for size in (24,32,40,48,56,64):
        draws = rng("design power",size).integers(len(c),size=(4000,size))
        p = []
        for base in (MENU.index(("replay",0)),conventional):
            for diff,effect in ((c[:,base]-c[:,chosen],16.),(o[:,chosen]-o[:,base],.02)):
                sims = diff[draws]-diff.mean()+effect
                lower = sims.mean(1)-student_t.ppf(.975,size-1)*sims.std(1,ddof=1)/np.sqrt(size)
                p.append(float((lower > 0).mean()))
        power.append({"n":size,"powers":p})
    n = next((r["n"] for r in power if min(r["powers"]) >= .8),64)
    dest = OUT/"choice.json"
    save_json(dest, {"budget":winner["bytes"],"chosen":chosen,"conventional":conventional,
                     "chosen_name":arm_name(chosen),"conventional_name":arm_name(conventional),
                     "n":n,"power":power,"frontier":frontier,"historical_lives":len(c),
                     "historical_return_cases":int(mask.sum()),
                     "calibration_arms":{arm_name(j):{"restricted_cost":float(score[j]),"collateral":float(collateral[j])}
                                         for j in range(len(MENU))}})
    seal(end,[ROOT/"stats61.py",ROOT/"CONTRASTES.md",OUT/"cal_scores_seal.json",OUT/"resources_seal.json",dest])
    print("Elección fijada:", arm_name(chosen), arm_name(conventional), n, "vidas por panel", flush=True)


def interval(values, draws):
    values = np.asarray(values,dtype=float)
    z = draws @ values / draws.sum(1)
    return {"mean":float(values.mean()),"ci":np.quantile(z,[.025,.975]).tolist(),"lives":len(values)}


def boot(n, *key):
    return rng("bootstrap lives",*key).multinomial(n,[1/n]*n,size=10000)


def describe(data, mask, chosen, base, draws):
    cost, collateral, worst = [data.means(k,mask) for k in ("cost","collateral","worst")]
    rates, instant = [data.means(k,mask) for k in ("hit","instant")]
    dcost, dhit = [data.means(k,mask) for k in ("dcost","dhit")]
    curve, novel = [data.means(k,mask).mean(0) for k in ("curve","dcurve")]
    info = dict(cases=int(mask.sum()), lives=len(cost), externally_damaged=int(data.values["verified"][mask].sum()),
                baseline_ba=float(data.means("prior",mask).mean()),lesioned_ba=float(data.means("injured",mask).mean()))
    ids = {"replay":0,"conventional":base,"scratch":MENU.index(("scratch",0)),
           "replay_fit":MENU.index(("replay_fit",0)), "structure":MENU.index(("structure",0))}
    contrasts = {}
    for label,j in ids.items():
        a = interval(cost[:,j]-cost[:,chosen],draws)
        o = interval(collateral[:,chosen]-collateral[:,j],draws)
        contrasts[label] = dict(saved=a,collateral=o,worst=interval(worst[:,chosen]-worst[:,j],draws),
                                novel_saved=interval(dcost[:,j]-dcost[:,chosen],draws),
                                passes=bool(a["mean"] >= 16 and a["ci"][0]>0 and o["ci"][0]>-.02))
    arms = {}
    for j in range(len(MENU)):
        arms[arm_name(j)] = dict(cost=interval(cost[:,j],draws),instant=float(instant[:,j].mean()),
                                  recovered=float(rates[:,j].mean()),censored=int((~data.values["hit"][mask,j]).sum()),
                                  curve=curve[j].tolist(),collateral=float(collateral[:,j].mean()),worst=float(worst[:,j].mean()),
                                  novel_cost=float(dcost[:,j].mean()),novel_curve=novel[j].tolist(),novel_recovered=float(dhit[:,j].mean()))
    return {"coverage":info,"contrasts":contrasts,"arms":arms}


def weighted_spearman(x, y, lives, sample):
    indexes = []
    for arr in (x,y):
        _, inverse = np.unique(arr,return_inverse=True)
        freq = np.zeros((sample.shape[1],inverse.max()+1))
        np.add.at(freq,(lives,inverse),1.)
        indexes.append((freq,inverse))
    estimates = []
    for counts in np.array_split(sample,50):
        w = counts[:,lives]
        center = (w.sum(1,keepdims=True)+1)/2
        ranks = []
        for freq,inv in indexes:
            density = counts@freq
            ranks.append((np.cumsum(density,axis=1)-.5*(density-1))[:,inv]-center)
        dx,dy = ranks
        den = np.sqrt((w*dx**2).sum(1)*(w*dy**2).sum(1))
        valid = den > 0
        estimates.extend(((w*dx*dy).sum(1)[valid]/den[valid]).tolist())
    if not estimates:
        return {"rho":None,"ci":None}
    return {"rho":float(spearmanr(x,y).statistic),"ci":np.quantile(estimates,[.025,.975]).tolist()}


def design_matrix(data, j):
    mask = data.where("return")
    rows = [r for r,keep in zip(data.rows,mask,strict=True) if keep]
    features = np.array([[1.,*(r["task"]//2 == k for k in (1,2,3)),r["capacity"],r["anchor_score"],
                          r["support_drop"],r["norm"],r["branch_replay"]/48] for r in rows])
    fidelity = -data.values["fidelity"][mask,j]
    y = data.values["cost"][mask,0] - data.values["cost"][mask,j]
    return np.column_stack([features,fidelity]), y, data.lives[mask]


def predictive(src,dest,j,sample):
    x,y,_ = design_matrix(src,j)
    z,target,lives = design_matrix(dest,j)
    errors = []
    for width in (x.shape[1]-1,x.shape[1]):
        coef = np.linalg.lstsq(x[:,:width],y,rcond=None)[0]
        errors.append(life_means(lives, abs(np.clip(z[:,:width]@coef,-192,192)-target)))
    _, compact = np.unique(lives,return_inverse=True)
    return {"rho":weighted_spearman(z[:,-1],target,compact,sample),
            "baseline_mae":float(errors[0].mean()),"plus_fidelity_mae":float(errors[1].mean()),
            "saved_mae":interval(errors[0]-errors[1],sample)}


def analyze():
    check(OUT/"scores_seal.json")
    dest,end = OUT/"summary.json", OUT/"analysis_seal.json"
    if end.exists():
        check(end)
        return
    choice = load_json(OUT/"choice.json")
    chosen,base,n = choice["chosen"],choice["conventional"],choice["n"]
    sets = {p:gather([(p,i) for i in range(n)],False) for p in PANELS}
    panels = {}
    for p,other in (PANELS,PANELS[::-1]):
        data = sets[p]
        phases = {}
        for moment in ("return","retained"):
            mask = data.where(moment)
            draws = boot(len(np.unique(data.lives[mask])),p,moment)
            sub = describe(data,mask,chosen,base,draws)
            sub["coverage"]["opportunities"] = 16*n
            sub["domains"] = {}
            for k,domain in enumerate(DOMAINS):
                m = data.where(moment,k)
                if not m.any():
                    sub["domains"][domain] = {"cases":0}
                    continue
                u = data.means("cost",m)
                ds = boot(len(u),p,moment,k)
                sub["domains"][domain] = dict(cases=int(m.sum()),lives=len(u),opportunities=4*n,
                    saved_replay=interval(u[:,0]-u[:,chosen],ds),saved_conventional=interval(u[:,base]-u[:,chosen],ds),
                    mean_curve=data.means("curve",m)[:,chosen].mean(0).tolist(),
                    replay_curve=data.means("curve",m)[:,0].mean(0).tolist(),
                    conventional_curve=data.means("curve",m)[:,base].mean(0).tolist())
            sub["capacity"] = {str(c): int(data.where(moment,capacity=c).sum()) for c in (1,2)}
            if moment == "return":
                sub["fidelity"] = {arm_name(j):predictive(sets[other],data,j,draws)
                                   for j in sorted({chosen,MENU.index(("prior",16))})}
                diagnostics = {}
                for j, (method,b) in enumerate(MENU):
                    spectra = data.values["spectra"][mask,j]
                    rank = spectra[:,1].astype(int)
                    valid = rank>0
                    cond = spectra[valid,2]/spectra[valid,1+rank[valid]] if valid.any() else []
                    diagnostics[arm_name(j)] = dict(mean_rank=float(rank.mean()),full_rank=int((rank==8).sum()),
                        zero_probes=int((spectra[:,0]==0).sum()),median_condition_positive=float(np.median(cond)) if len(cond) else None,
                        bytes_total=float(data.values["lengths"][mask,j,0].mean()),
                        bytes_mean_nonpadding=float(data.values["lengths"][mask,j,1].mean()),
                        mean_margin_rmse=float(data.values["fidelity"][mask,j].mean()))
                sub["encoding"] = diagnostics
            phases[moment] = sub
        panels[p] = phases
    h5 = all(panels[p]["return"]["contrasts"]["replay"]["passes"] for p in PANELS)
    beats = h5 and all(panels[p]["return"]["contrasts"]["conventional"]["passes"] for p in PANELS)
    res = resources()
    save_json(dest, {"panels":panels,"choice":choice,"h5_vs_replay":h5,"superior_to_conventional":beats,
                     "shared_bytes":{k:res[k].nbytes for k in ("mean","cov","centers","donors")},
                     "resources_file_bytes":(OUT/"resources.npz").stat().st_size,
                     "training_branches":int(res["n"]),"sensor_info":load_json(OUT/"sensors"/f"public_{n}_info.json")})
    seal(end,[dest,OUT/"scores_seal.json",OUT/"choice_seal.json",ROOT/"stats61.py"])
    print("Contrastes cerrados:",h5,beats,flush=True)
