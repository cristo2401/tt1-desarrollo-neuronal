"""Árbitro de cintas independiente, reconstrucción de curvas y prueba funcional."""
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.stats import t
from arena70 import Arena,Layout,NORTH,SOUTH,EAST
from base72 import digest,load_json,sha
from birth80 import Child
from design_r2 import read_group
from diseno81 import commit
from adaptador84 import build_layout,engine_for,official,seeds
from diseno84 import AUX,CUTS,HERE,OLD82,OUT,TAGS,indices,integrity,key,roster,scout_index
from vida84 import births,memory_world,reference,repair,segment,stream,warm


def history_test():
    walls=np.zeros((1,7,7),bool)
    starts=np.array([[[3,2],[0,6]]])
    pulses=np.zeros((5,1,7,7),bool)
    pulses[:2,0,[2,4],2]=True
    pulses[3,0,2,3]=True
    layout=Layout(walls,starts,pulses)
    games=[official()(layout),official()(layout)]
    for g,path in zip(games,((NORTH,SOUTH,EAST),(SOUTH,NORTH,EAST)),strict=True):
        for a in path:
            g.step(np.array([[a,NORTH]]))
    for left,right in zip(games[0].observe(),games[1].observe(),strict=True):
        for attr in ("tiles","step","horizon","previous_action","reward"):
            np.testing.assert_array_equal(getattr(left,attr),getattr(right,attr))
    assert games[0].last_zone[0,0]!=games[1].last_zone[0,0]
    rewards=[]
    for g in games:
        restored=official().restore(g.snapshot())
        action=np.array([[NORTH,NORTH]])
        got=g.step(action)
        np.testing.assert_array_equal(restored.step(action).reward,got.reward)
        rewards.append(int(got.reward[0,0]))
    assert rewards==[0,1]
    return dict(visible_identical=True,same_action=NORTH,rewards=rewards,reachable_histories=True,restored=True)


def referee(layout,seats,tapes):
    """La arena base cuenta recursos, el árbitro agrega por su cuenta la regla M8."""
    game=Arena(layout)
    ids=np.arange(game.batch)
    assert tapes.shape==(game.batch,game.horizon) and (tapes<16).all()
    last=np.full((game.batch,2),-1)
    credited=np.zeros_like(last)
    for encoded in tapes.T:
        a,b=encoded%4,encoded//4
        move=game.step(np.column_stack((np.where(seats,b,a),np.where(seats,a,b))))
        took=move.collected.astype(bool)
        zone=game.pos[:,:,0]>game.size//2
        credited+=took & ((last==-1)|(last!=zone))
        last=np.where(took,zone,last)
    return [np.column_stack((v[ids,seats],v[ids,1-seats])) for v in (game.scores,credited)]


def decode(txt):
    return np.frombuffer(base64.b64decode(txt,validate=True),dtype=np.uint8)


def time_metric(score,target,horizon):
    for j,v in enumerate(score):
        if v>=target and (j==0 or score[j-1]>=target):
            return 4*j,True
    return horizon,False


def lot(job):
    p,side,stamp=job
    row=load_json(OUT/"cohortes.json")["rows"][2*p+side]
    folder=OUT/"vidas"/f"l{p:02d}"/f"lado{side}"
    s=load_json(folder/"resumen.json")
    cs,names,active=births(row)
    n=len(cs); mem=[i for i,name in enumerate(names) if name in AUX]
    assert s["source"]==stamp and s["arms"]==names
    natals=[digest(c.sealed()) for c in cs]
    assert s["births"]==natals
    w=memory_world(p,side)
    pre=warm(w,[cs[i] for i in mem])
    assert pre==s["pre"]
    contract=digest([stamp,p,side,row,natals,pre])
    assert contract==s["contract"]
    bank=seeds()
    streams=[stream(bank,p,side,exam) for exam in (False,True)]
    for exam,rows in enumerate(streams):
        start,end=(128,192) if exam else (0,128)
        rootids=indices(p,side,bool(exam))
        assert len(set(rootids))==len(rootids) and all(start<=i<end for i in rootids)
        for j,r in enumerate(rows):
            assert r["seed"]==bank[rootids[j//2]] and r["seat"]==j%2
            assert r["scout_seed"]==bank[scout_index(p,side,bool(exam),j//2)]
    layouts=[build_layout(rows,"seed") for rows in streams]
    train_layout=layouts[0]; eval_layout=layouts[1]
    seats=np.array([r["seat"] for r in streams[1]])
    labels=np.array(names); ids=np.arange(n)
    results=[]; last_hash=None; count=Counter(); events=Counter()
    physical_sizes=[]
    for b in range(4):
        f=folder/f"b{b}.json.gz"
        receipt=load_json(folder/f"b{b}.recibo.json")
        assert (receipt["contract"],receipt["previous"],receipt["sha"])==(contract,last_hash,sha(f))
        last_hash=receipt["sha"]; count["cpu_s"]+=receipt["cpu"]; count["peak_mib"]=max(count["peak_mib"],receipt["peak_mib"])
        raw=read_group(f)
        assert (raw["lo"],raw["hi"])==(b*24,(b+1)*24)
        if p==side==0 and b in (0,3):
            check=segment(engine_for(p,side),cs,active,raw["lo"],raw["hi"])
            assert digest(check)==digest(raw)
            count["segment_replays"]+=1
        # Agrupar juegos con el mismo reloj reduce las llamadas al árbitro.
        stack=[]; mi=[]; trained_m=[]; gross_m=[]; points_m=[]
        for j,v in enumerate(raw["training"]):
            tape=decode(v["actions"]).reshape(n,40)
            assert sha256(tape.tobytes()).hexdigest()==v["tape"]
            stack.append(tape); mi.extend([b*24+j]*n)
            trained_m.extend(v["margins"]); gross_m.extend(v["gross"]); points_m.extend(v["points"])
            for tag,ops in zip(names,v["ops"],strict=True):
                for item in ops:
                    events[(tag+"|"+item)]+=1
            count["practice"]+=n
            count["native_updates"]+=sum(active)
        mi=np.asarray(mi)
        gross,points=referee(train_layout.take(mi),mi%2,np.concatenate(stack))
        np.testing.assert_array_equal(gross,gross_m); np.testing.assert_array_equal(points,points_m)
        np.testing.assert_array_equal(points[:,0]-points[:,1],trained_m)
        for rec in raw["reads"]:
            measured=[]
            for lo in range(0,n,8):
                tapes=np.array([decode(v).reshape(32,40) for v in rec["actions"][lo:lo+8]])
                size=len(tapes)
                assert [sha256(x.tobytes()).hexdigest() for x in tapes]==rec["tapes"][lo:lo+size]
                gg,pp=referee(eval_layout.take(np.tile(np.arange(32),size)),np.tile(seats,size),tapes.reshape(-1,40))
                gg=gg.reshape(size,32,2); pp=pp.reshape(size,32,2)
                np.testing.assert_array_equal(gg.sum(1),rec["gross"][lo:lo+size])
                np.testing.assert_array_equal(pp.sum(1),rec["points"][lo:lo+size])
                margins=pp[:,:,0]-pp[:,:,1]
                np.testing.assert_array_equal(margins,rec["margins"][lo:lo+size])
                measured.extend(margins.tolist())
            count["exams"]+=32*n
            results.append(np.asarray(measured))
        physical_sizes.extend([x["total"] for x in raw["size"]])
        cs=[Child.rehydrate(x) for x in raw["end"]]
        for c,tag,on,natal in zip(cs,names,active,natals,strict=True):
            assert c.member.age==((96 if tag in AUX else 0)+(b+1)*24)*int(on)
            if not on:
                assert digest(c.sealed())==natal
    assert last_hash==s["chain"]
    assert s["post"]==reference(w,[cs[i] for i in mem]) and s["return_a"]==repair(w,[cs[i] for i in mem])
    z=np.array(results)
    assert z.shape==(25,n,32)
    # Cálculo independiente, incluyendo censura y pesos de los mapas.
    y=((z>0)*100+(z==0)*50).mean(2)
    initial=y[0,labels=="g0"][0]
    assert (y[0,~np.isin(labels,AUX)]==initial).all()
    assert (y[:,labels=="congelado"]==initial).all()
    values=[]
    for j in ids:
        clock,hit=time_metric(y[:,j],60,96)
        auc=(y[0,j]/2+y[-1,j]/2+y[1:-1,j].sum())/24
        values.append([clock,100*hit,y[0,j],auc,y[-1,j]])
    mean=[np.array(values)[labels==tag].mean(0) for tag in TAGS]
    curves=[y[:,labels==tag].mean(1) for tag in TAGS]
    finals=[((np.sign(z[-1,labels==tag])+1)*50).reshape(-1,4,4,2).mean((0,1,3)) for tag in TAGS]
    aux=[]
    for j in range(2):
        t,h=time_metric(np.array(s["return_a"])[:,j],pre[0][j]-5,24)
        aux.append(dict(pre=np.array(pre)[:,j].tolist(),post=np.array(s["post"])[:,j].tolist(),
                        change=float(np.mean(np.array(s["post"])[:,j]-np.array(pre)[:,j])),recovery=[t,h]))
    # Conversion des ressources, action route et mémoire du juge dans les exámenes terminaux.
    record=raw["reads"][-1]
    resource=[]
    for tag in TAGS:
        mask=labels==tag
        resource.append([int(np.array(record[field])[mask,0].sum()) for field in ("gross","points")])
    count["worlds"]+=1
    count["lives"]+=n
    count["max_params"]=max(physical_sizes)
    return mean,curves,finals,aux,dict(count),dict(events),resource


def audit(stamp,workers):
    result=load_json(OUT/"resultados.json")
    sealed=load_json(OUT/"vidas_sello.json")
    assert sealed["source"]==result["source"]==stamp and len(sealed["files"])==32
    assert all(sha(OUT/f)==h for f,h in sealed["files"].items())
    assert digest(roster())==digest(load_json(OUT/"cohortes.json")["rows"])
    assert load_json(OUT/"apertura.json")["receipt"]==sha(HERE.parents[1]/"phase7/phase7_2/artifacts/reserva_m8.json")
    integrity()
    bank=seeds()
    blocks=[set(bank[i:j]) for i,j in ((0,128),(128,192),(192,224),(224,256))]
    assert sum(map(len,blocks))==len(set.union(*blocks))==256
    jobs=[(p,s,stamp) for p,s in product(range(16),range(2))]
    count=Counter(); ops=Counter(); gross=[]
    values=[]; curves=[]; opponents=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (p,s,_),(v,c,o,mem,total,events,resources) in zip(jobs,pool.map(lot,jobs),strict=True):
            assert mem==result["memory"][p][s]
            values.append(v); curves.append(c); opponents.append(o); gross.append(resources)
            ops.update(events)
            for name,k in total.items():
                count[name]=max(count[name],k) if name in ("peak_mib","max_params") else count[name]+k
    for key,matrix in (("units",values),("curves",curves),("opponents",opponents)):
        x=np.asarray(matrix); x=x.reshape(16,2,*x.shape[1:]).mean(1)
        np.testing.assert_allclose(result[key],x,rtol=0,atol=1e-9)
    u=np.asarray(result["units"]); d=u[:,0,0]-u[:,1,0]
    def check_est(x,obj,alpha=.05):
        h=t.ppf(1-alpha/2,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
        np.testing.assert_allclose([x.mean()-h,x.mean()+h],obj["ci"],rtol=0,atol=1e-9)
    check_est(d,result["saving"])
    for z,est in zip((d[:8],d[8:]),result["panels"],strict=True):
        check_est(z,est)
    delta=u[:,1]-u[:,0]
    retention=np.array([np.mean([v[1]["change"]-v[0]["change"] for v in row]) for row in result["memory"]])
    for k,z in (("natal",delta[:,2]),("area",delta[:,3]),("retencion",retention)):
        check_est(z,result["guards"][k],.05/3)
    test=history_test()
    assert result["h7_numeric"]==bool(d.mean()>=4 and min(x["ci"][0] for x in result["panels"])>0 and
                                       min(x["ci"][0] for x in result["guards"].values())>-5)
    assert result["h7_supported"]==(result["h7_numeric"] and result["heldout_valid"])
    eco=load_json(OLD82/"resultados.json")["eco"]
    assert result["h8_supported"]==(eco["specialization"]["passed"] and result["h8_transfer"]["ci"][0]>-2 and result["heldout_valid"])
    assert result["g5"]==(min(eco["controls"])>=15 and result["heldout_valid"] and test["visible_identical"])
    assert count["worlds"]==32 and count["segment_replays"]==2
    commit(OUT/"auditoria.json",dict(result=sha(OUT/"resultados.json"),verified=True,history=test,cost=count,ops=ops,
           resources=np.array(gross).reshape(16,2,len(TAGS),2).tolist(),root_partitions=[len(x) for x in blocks]))
    print("Auditoría de M8 ·",count["practice"]+count["exams"],"partidas rearbitradas",flush=True)
