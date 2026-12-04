"""Offline multi-outcome action-value model. Deployment reads only public candidate features."""
from functools import lru_cache
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from access_r4 import FEATURES
from design_r4 import OUT,GROUP,SIZES,CONFIGS,blockfile,load_json,read_group,write_group,save_json,seed

TARGETS=("objetivo_ahora","objetivo_8","otras_ahora","otras_8","mayor_dano_ahora")

class Forest:
    def __init__(self,data):
        if data["features"]!=list(FEATURES) or data["targets"]!=list(TARGETS):
            raise ValueError("sensores o resultados incompatibles")
        self.starts=np.array(data["roots"])
        self.feature=np.array(data["feature"])
        self.threshold=np.array(data["threshold"])
        self.left=np.array(data["left"])
        self.right=np.array(data["right"])
        self.values=np.array(data["values"])

    def predict(self,x):
        x=np.asarray(x,dtype=float)
        nodes=np.broadcast_to(self.starts,(len(x),len(self.starts))).copy()
        rows=np.arange(len(x))[:,None]
        while True:
            f=self.feature[nodes]
            if (f<0).all():
                break
            right=x[rows,np.maximum(f,0)]>self.threshold[nodes]
            nodes=np.where(f<0,nodes,np.where(right,self.right[nodes],self.left[nodes]))
        return self.values[nodes].mean(axis=1)

@lru_cache(maxsize=1)
def forest():
    return Forest(read_group(OUT/"selector.json.gz"))

def fit():
    rows=[]
    for start in range(0,SIZES["desarrollo"],GROUP):
        for b in range(5):
            group=read_group(blockfile("desarrollo",start,b))
            for r in group["rows"]:
                for event in r["events"]:
                    if "targets" in event:
                        rows.extend((x,y) for op,x,y in zip(event["menu"],event["x"],event["targets"],strict=True) if op[0]!="reusar")
    x,y=(np.asarray(v) for v in zip(*rows,strict=True))
    model=ExtraTreesRegressor(n_estimators=24,max_depth=9,min_samples_leaf=12,max_features=.9,
                              random_state=730421,n_jobs=1).fit(x,y)
    data=dict(features=list(FEATURES),targets=list(TARGETS),roots=[],feature=[],left=[],right=[],threshold=[],values=[])
    for tree in model.estimators_:
        tr=tree.tree_
        off=len(data["feature"])
        data["roots"].append(off)
        for field in ("feature","threshold"):
            data[field].extend(getattr(tr,field).tolist())
        for name,index in (("left",tr.children_left),("right",tr.children_right)):
            data[name].extend(np.where(index>=0,index+off,-1).tolist())
        data["values"].extend(tr.value[:,:,0].tolist())
    exported=Forest(data)
    np.testing.assert_allclose(exported.predict(x[::17]),model.predict(x[::17]),atol=1e-9)
    write_group(OUT/"selector.json.gz",data)
    save_json(OUT/"ajuste.json",dict(rows=len(rows),nodes=len(data["feature"]),trees=len(data["roots"]),
              target_mean=y.mean(0).tolist(),target_std=y.std(0).tolist(),features=list(FEATURES),
              importance=model.feature_importances_.tolist()))
    forest.cache_clear()

def choice(arm,menu,x,legacy,entry,config,exploration_key=None):
    original=next(i for i,o in enumerate(menu) if o.kind==legacy)
    wakes=[i for i,o in enumerate(menu) if o.kind=="reactivar"]
    if not wakes or arm=="r3":
        return original
    if arm=="muestreo":
        split,league,member,age,arr=exploration_key
        key=seed("politica-exploracion-r4",split,league,member,age,arr)
        regime=(league+member)%4
        if regime==0:
            return original
        if regime==1 and key%5:
            # Public card retrieval heuristic covers selective and erroneous decisions.
            cold_distance=x[wakes[0]][FEATURES.index("archivo_distancia")]
            if cold_distance==0:
                return min(wakes,key=lambda i:(x[i][8],-x[i][4]))
            return 0
        return int((key//7)%len(menu))
    values=forest().predict(x)
    return ranked_choice(arm,menu,values,entry,config)

def ranked_choice(arm,menu,values,entry,config):
    values=np.array(values,copy=True)
    values[0]=0.
    weight,margin=CONFIGS[config]
    merit=(values[:,0]+values[:,1])/2+weight*(values[:,2]+values[:,3])/2-.12*np.maximum(values[:,4]-3.,0.)
    wake=[i for i,o in enumerate(menu) if o.kind=="reactivar"]
    others=[i for i,o in enumerate(menu) if o.kind!="reactivar"]
    best=max(others,key=lambda i:merit[i])
    w=max(wake,key=lambda i:merit[i])
    if arm=="siempre" or (arm=="siempre_cambio" and entry):
        return w
    if arm in ("sin_reactivar","siempre_cambio"):
        return best
    if arm not in ("selectivo",*CONFIGS):
        raise ValueError(arm)
    return w if merit[w]>merit[best]+margin else best

@lru_cache(maxsize=1)
def frozen_config():
    return load_json(OUT/"politica_congelada.json")["config"]
