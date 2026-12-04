"""Estimación por liga independiente y diagnóstico de los duelos cruzados."""
from itertools import combinations
import numpy as np
from scipy.stats import nct, t
from base72 import load_json
from design_r2 import read_group
from design82 import FIELDS, METHODS, N, NODES, OUT, ROUNDS, SIZE, home, outside_home
from diseno81 import commit
from estadistica_r4 import interval
from judge82 import ANCHORS, baseline
from league82 import verify_seal
from motor82 import points

PRIMARY=(("reciente","fijo"),("reciente","donante"),("liga","reciente"))
SECONDARY=(("diversa","liga"),("reciente","por_tasa"),("reciente","tasa_fija"),("reciente","sin_reactivar"))


def exterior_values(pod,method,g):
    physical=baseline(method) if g==0 and method!="anclas" else method
    folder=outside_home(pod,physical,g)
    s=load_json(folder/"resumen.json")
    slots=len(ANCHORS) if method=="anclas" else SIZE
    m=np.array([r["metrics"] for r in s["rows"]]).reshape(2,2,slots,len(FIELDS))
    opponents=np.asarray([r["by_rival"] for r in s["rows"]]).reshape(2,2,slots,3)
    by_six=opponents.mean((0,2)).ravel()
    assert np.isclose(by_six.mean(),m[:,:,:,0].mean())
    if method=="anclas":
        return m.mean((0,1))
    metrics=m.mean((0,1,2))
    metrics[-1]=by_six.min()
    return metrics,by_six


def difficulty():
    strength,profiles=[],[]
    for pod in range(N):
        distances,full=[],[]
        for g in range(1,ROUNDS):
            plan=load_json(home(pod,"donante",g)/"plan.json")
            for row in plan["schedules"]:
                distances.extend(row["check_strength"])
                full.extend(row["check_profile"])
        strength.append(distances)
        profiles.append(full)
    errors=np.asarray(strength)
    return dict(strength=strength,profiles=profiles,mean=float(errors.mean()),
                coverage=float((errors<=10).mean()),mean_profile=float(np.mean(profiles)),
                passed=bool(errors.mean()<=5 and (errors<=10).mean()>=.75))


def size_for(sd):
    for n in range(4,513):
        if sd<=1e-12:
            return n
        crit=t.ppf(1-.05/(2*len(PRIMARY)),n-1)
        delta=2*np.sqrt(n)/sd
        if nct.sf(crit,n-1,delta)+nct.cdf(-crit,n-1,delta)>=.8:
            return n
    return None


def main_effects():
    data=np.zeros((N,len(METHODS),2,len(FIELDS)))
    rivals=np.zeros((N,len(METHODS),2,6))
    gaps=np.zeros((N,len(METHODS),9))
    anchors=[]
    for p in range(N):
        anchors.append(exterior_values(p,"anclas",0))
        for j,m in enumerate(METHODS):
            for i,g in enumerate((0,ROUNDS)):
                data[p,j,i],rivals[p,j,i]=exterior_values(p,m,g)
            raw=load_json(outside_home(p,m,ROUNDS)/"juicio.json")["gap"]
            gaps[p,j]=[points([r["margins"] for r in target["records"]]).mean() for target in raw]
    anchors=np.array(anchors)
    assert np.array_equal(anchors[:,0],anchors[:,3])
    plastic=anchors[:,0,0]-anchors[:,2,0]
    controls=[float(v.mean()) for v in np.array_split(plastic,2)]
    match=difficulty()
    effects={}
    change=data[:,:,1]-data[:,:,0]
    for left,right in (*PRIMARY,*SECONDARY):
        i,j=METHODS.index(left),METHODS.index(right)
        x=change[:,i]-change[:,j]
        primary=(left,right) in PRIMARY
        est=interval(x[:,0],.05/len(PRIMARY) if primary else .05)
        half=[interval(v) for v in np.array_split(x[:,0],2)]
        ok=bool(est["mean"]>=2 and est["ci"][0]>0 and min(v["mean"] for v in half)>0 and min(controls)>=15)
        if right=="donante":
            ok=ok and match["passed"]
        effects[left+"-"+right]=dict(primary=primary,area=est,panels=half,positive=int((x[:,0]>0).sum()),
                                     values=x[:,0].tolist(), passed=ok if primary else None,
                                     size_for_two=size_for(x[:,0].std(ddof=1)) if primary else None,
                                     secondary={f:interval(x[:,k]) for k,f in enumerate(FIELDS)})
    # Brecha entre tres rivales del calendario propio y seis rivales del juez, con pesos iguales por rival.
    gap=gaps[:,:,:3].mean(2)-gaps[:,:,3:].mean(2)
    i,j=METHODS.index("liga"),METHODS.index("reciente")
    reduction=gap[:,j]-gap[:,i]
    area=data[:,i,1,0]-data[:,j,1,0]
    worst=gaps[:,i,3:].min(1)-gaps[:,j,3:].min(1)
    split=[float(v.mean()) for v in np.array_split(reduction,2)]
    win,ni_area,ni_worst=interval(reduction),interval(area,.10),interval(worst,.10)
    h8=bool(win["mean"]>=2 and win["ci"][0]>0 and min(split)>0 and ni_area["ci"][0]>-2 and ni_worst["ci"][0]>-2)
    return dict(methods=METHODS,fields=FIELDS,units=data.tolist(),rivals=rivals.tolist(),gap_scores=gaps.tolist(),
                anchors=anchors.tolist(),controls=controls,calibration=match,effects=effects,
                gaps={m:interval(gap[:,k]) for k,m in enumerate(METHODS)},
                specialization=dict(reduction=win,panels=split,ni_area=ni_area,ni_worst=ni_worst,passed=h8))


def cross_effects():
    n=len(NODES)
    result={}
    for stage in ("before","after"):
        matrices=[]
        for pair in range(N//2):
            data=[]
            for side in (0,1):
                raw=read_group(OUT/"cruces"/f"p{pair:02d}"/f"lado{side}.json.gz")
                data.append(points(raw[stage]["margins"]).reshape(n,n))
            directed=np.mean(data,axis=0)
            matrices.append((directed+100-directed.T)/2)
        xs=np.asarray(matrices)
        assert np.allclose(xs+xs.transpose(0,2,1),100)
        mean=xs.mean(0)
        edges=(mean>55)&((xs>50).sum(0)>=6)
        cycles=[]
        for a,b,c in combinations(range(n),3):
            if edges[a,b] and edges[b,c] and edges[c,a]:
                cycles.append([a,b,c])
            elif edges[a,c] and edges[c,b] and edges[b,a]:
                cycles.append([a,c,b])
        result[stage]=dict(mean=mean.tolist(),pairs=xs.tolist(),edges=edges.tolist(),cycles=cycles)
    return dict(nodes=NODES,phases=result)


def analyse(stamp):
    deps={tag:verify_seal(tag,stamp) for tag in ("juez","cruces")}
    value=dict(source=stamp,judges=deps,eco=main_effects(),cross=cross_effects())
    commit(OUT/"resultados.json",value)
    print("Contrastes de área ·",[(k,round(v["area"]["mean"],3)) for k,v in value["eco"]["effects"].items()],flush=True)
