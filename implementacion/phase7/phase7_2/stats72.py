"""Equal-family league endpoints, clustered inference and simultaneous intervals on cross-play edges."""
from collections import defaultdict
from itertools import combinations,product
import numpy as np
from scipy.stats import t
from base72 import OUT,ARMS,FAMILIES,KNOWN,CUTS,boot,ci,unit,load_json,save_json,seed
from judge72 import NODES


def wdl(raw,pairs):
    x=np.asarray(raw[:2*pairs])
    return np.array([(x>0).sum(),(x==0).sum(),(x<0).sum()],dtype=int)


def value(counts):
    w,t,l=counts
    return float(100*(w+.5*t)/(w+t+l))


def summarize(raw,pairs):
    d={}
    cells={}
    matrix={}
    for terrain,items in raw["tables"].items():
        grouped=defaultdict(lambda:np.zeros(3,dtype=int))
        for cell in items:
            kind,arm,t_or_other,member,opp=cell["key"]
            counts=wdl(cell["margins"],pairs)
            if kind=="matriz":
                key=(arm,t_or_other)
                matrix[key]=matrix.get(key,np.zeros(3,dtype=int))+counts
            else:
                family=opp.split("/")[0] if kind in ("familia","control") else opp
                grouped[kind,arm,t_or_other,family]+=counts
        cells[terrain]={"|".join(map(str,k)):v.tolist() for k,v in grouped.items()}
        families=sorted({k[3] for k in grouped if k[0]=="control"})
        for arm in (*ARMS,"recolector"):
            prefix="control" if arm=="recolector" else "familia"
            fams=[value(grouped[prefix,arm,12,k]) for k in families]
            if arm!="recolector":
                for cut in CUTS:
                    group=[grouped.get((prefix,arm,cut,k)) for k in families]
                    if all(v is not None for v in group):
                        d[f"{terrain}/{arm}/nuevos{cut}"]=float(np.mean([value(v) for v in group]))
            for name,x in zip(families,fams,strict=True):
                d[f"{terrain}/{arm}/{name}"]=x
            d[f"{terrain}/{arm}/media"]=float(np.mean(fams))
            d[f"{terrain}/{arm}/peor"]=min(fams)
            d[f"{terrain}/{arm}/cobertura"]=float(100*np.mean(np.asarray(fams)>=50))
            if arm!="recolector":
                for cut in (CUTS if terrain=="normal" else (12,)):
                    known=[value(grouped["comun",arm,cut,k]) for k in KNOWN]
                    d[f"{terrain}/{arm}/conocidos{cut}"]=float(np.mean(known))
                    d[f"{terrain}/{arm}/vs_recolector{cut}"]=value(grouped["comun",arm,cut,"recolector"])
                if terrain=="normal":
                    refs=[k[3] for k in grouped if k[:3]==("comun",arm,12) and k[3].startswith("externa_")]
                    for cut in CUTS:
                        d[f"{arm}/externas{cut}"]=np.mean([value(grouped["comun",arm,cut,k]) for k in refs]).item()
                    anchors=[*KNOWN,*refs]
                    forget=[max(value(grouped["comun",arm,t,k]) for t in CUTS)-value(grouped["comun",arm,12,k]) for k in anchors]
                    d[f"{arm}/olvido"]=float(np.mean(forget))
        for kind in ("din","fija"):
            d[f"{terrain}/archivo_{kind}"]=d[f"{terrain}/{kind}_archivo/media"]-d[f"{terrain}/{kind}_reciente/media"]
        for pool in ("archivo","reciente"):
            d[f"{terrain}/fija_menos_din_{pool}"]=d[f"{terrain}/fija_{pool}/media"]-d[f"{terrain}/din_{pool}/media"]
        d[f"{terrain}/interaccion"]=d[f"{terrain}/archivo_din"]-d[f"{terrain}/archivo_fija"]
    d["primario"]=d["normal/archivo_din"]
    d["din/archivo_olvido"]=d["din_archivo/olvido"]-d["din_reciente/olvido"]
    d["fija/archivo_olvido"]=d["fija_archivo/olvido"]-d["fija_reciente/olvido"]
    return d,cells,matrix


def precision():
    proxy=(*(("piloto",i) for i in range(4)),*(("precision",i) for i in range(12)))
    allrows=[load_json(unit(p,i)/"juicio.json") for p,i in proxy]
    candidates=[]
    for pairs in (8,16,32):
        xs=np.array([summarize(r,pairs)[0]["primario"] for r in allrows])
        centered=xs-xs.mean()
        sd=max(3.,float(xs.std(ddof=1)))
        for n in (8,12,20,32,48,64,80,96,128):
            rng=np.random.default_rng(seed("potencia",n,pairs))
            res=rng.choice(centered,(2,12000,n))
            means=res.mean(2)
            half=t.ppf(.975,n-1)*np.maximum(res.std(2,ddof=1),3.)/np.sqrt(n)
            def power(effect,material):
                ok=means+effect>half
                if material:
                    ok &= means+effect>=3
                return float(ok.all(axis=0).mean())
            # Core training, focal evaluations (all outputs), plus transfer. A fixed workload per pair of leagues.
            candidates.append(dict(pairs=pairs,n=n,sd=sd,dual_sign=power(3,False),
                                   dual_material3=power(3,True),dual_material5=power(5,True),
                                   cost=n*(800+2*pairs*(EVAL_FIXTURES+ADAPT_FIXTURES)+384)))
    options=[v for v in candidates if v["dual_sign"]>=.80 and v["pairs"]>=16]
    choice=min(options,key=lambda v:(v["cost"],v["n"])) if options else max((v for v in candidates if v["pairs"]>=16),key=lambda v:v["dual_sign"])
    return dict(choice=choice,grid=candidates,eligible=bool(options),pilot_pairs=len(allrows))


# 4 arms x 2 players x 11 anchors x 4 cuts, plus 8 protected policies x 9 focal players,
# 5 familiar anchors on the shifted map, another 8 protected policies x 9, and 79 cross-play fixtures.
from judge72 import NODES as MATRIX_NODES
from itertools import combinations_with_replacement
MATRIX_FIXTURES=sum(1 if l==r else (1 if l=="recolector" else 2)*(1 if r=="recolector" else 2)
                    for l,r in combinations_with_replacement(MATRIX_NODES,2))
EVAL_FIXTURES=4*2*11*4+2*8*9+5*8+MATRIX_FIXTURES+3*8*8
ADAPT_FIXTURES=4*2*(4+2+3)


def paired_sign(x):
    x=np.asarray(x)
    if len(x)<=15:
        signs=np.array(list(product((-1.,1.),repeat=len(x))))
        return float((np.abs(signs@x)>=abs(x.sum())-1e-12).mean())
    rng=np.random.default_rng(seed("signos",len(x)))
    exceed=0
    for _ in range(40):
        signs=rng.choice([-1,1],(1000,len(x)))
        exceed+=int((np.abs(signs@x)>=abs(x.sum())-1e-12).sum())
    return (exceed+1)/40001


def matrix_summary(items,draws):
    edges=list(combinations(NODES,2))
    arr=np.array([[value(m[k]) for k in edges] for m in items])
    bootmean=np.stack([col[draws].mean(axis=1) for col in arr.T],axis=1)
    avg=arr.mean(0)
    se=arr.std(0,ddof=1)/np.sqrt(len(arr))
    scale=np.maximum(se,1e-8)
    critical=float(np.quantile(np.abs((bootmean-avg)/scale).max(axis=1),.95))
    cells={}
    for j,(a,b) in enumerate(edges):
        ordinary=np.quantile(bootmean[:,j],[.025,.975]).tolist()
        total=sum((m[a,b] for m in items),np.zeros(3,dtype=int))
        l,h=max(0,avg[j]-critical*se[j]),min(100,avg[j]+critical*se[j])
        cells[a+"|"+b]=dict(mean=avg[j].item(),ci=ordinary,sim=[float(l),float(h)],wdl=total.tolist(),games=int(total.sum()))
    for a in NODES:
        total=sum((m[a,a] for m in items),np.zeros(3,dtype=int))
        cells[a+"|"+a]=dict(mean=50.,ci=[50.,50.],sim=[50.,50.],wdl=(total+total[::-1]).tolist(),games=int(total.sum()))
    def beats(a,b,sim):
        if NODES.index(a)<NODES.index(b):
            c=cells[a+"|"+b]
            return (c["sim"][0] if sim else c["mean"])>50
        c=cells[b+"|"+a]
        return (c["sim"][1] if sim else c["mean"])<50
    cycles={}
    for sim in (False,True):
        found=[]
        for a,b,c in combinations(NODES,3):
            for left,mid,right in ((a,b,c),(a,c,b)):
                if beats(left,mid,sim) and beats(mid,right,sim) and beats(right,left,sim):
                    found.append([left,mid,right])
        cycles["simultaneos" if sim else "puntuales"]=found
    return dict(cells=cells,cycles=cycles,critical=critical,nodes=list(NODES))


def stats(panel,n,pairs):
    records=[summarize(load_json(unit(panel,i)/"juicio.json"),pairs) for i in range(n)]
    draws=boot(panel,n)
    values=[r[0] for r in records]
    from league72 import checkpoint
    for i,d in enumerate(values):
        times={}
        for arm in ARMS:
            elapsed=[checkpoint(panel,i,arm,b)["cpu_s"] for b in range(1,13)]
            times[arm]=np.r_[0.,np.cumsum(elapsed)][list(CUTS)]
            d[arm+"/cpu"]=float(sum(elapsed))
        for a,b in (("din_archivo","din_reciente"),("fija_archivo","fija_reciente"),
                    ("fija_archivo","din_archivo"),("fija_reciente","din_reciente")):
            budget=min(times[a][-1],times[b][-1])
            def at(arm):
                return np.interp(budget,times[arm],[d[f"normal/{arm}/nuevos{t}"] for t in CUTS])
            d["cpu/"+a+"-"+b]=float(at(a)-at(b))
    estimates={k:ci([d[k] for d in values],draws) for k in values[0]}
    detailed={}
    for terrain in records[0][1]:
        detailed[terrain]={}
        for k in records[0][1][terrain]:
            counts=np.array([r[1][terrain][k] for r in records])
            total=counts.sum(0)
            detailed[terrain][k]=dict(wdl=total.tolist(),games=int(total.sum()),
                                      paired_maps=int(total.sum()//2),**ci([value(v) for v in counts],draws))
    primary=estimates["primario"]
    return dict(n=n,pairs=pairs,estimates=estimates,leagues=values,by_opponent=detailed,
                matrix=matrix_summary([r[2] for r in records],draws),p_sign=paired_sign([v["primario"] for v in values]),
                archive_wins=primary["mean"]>=3 and primary["lo"]>0,
                equivalent_3=primary["lo"]>-3 and primary["hi"]<3)
