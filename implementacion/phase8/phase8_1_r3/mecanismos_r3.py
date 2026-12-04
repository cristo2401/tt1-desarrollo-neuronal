"""Controles directos del gradiente y del umbral de reactivación a estado fijo."""
from copy import deepcopy

import numpy as np
from banks80 import DEVELOPMENT, grid_game, view
from base72 import digest, load_json, sha
from birth80 import Child, PublicCards, nacer
from design_r2 import read_group
from diseno81 import RUNS, commit
from diseno_arena import Cell
from diseno_r3 import ARMS, DOSES, HERE, OUT, PREV, Trial, genomes
from pilot80 import folder, paths
from player_r2 import Member
from simular_arena import stimuli


def weights(child):
    return np.concatenate([vec for head in child.member.body.heads for vec in (head.common,head.live[0])])


def rate_probe():
    indices=[0]+[i for i,a in enumerate(ARMS) if a.gene=="tasa"]
    trials=[]
    for r in RUNS:
        c=Trial("control_gradiente",r,0,0,0,r%2)
        task=r%3
        tickets,cues,_=stimuli(c.space("mapa",0),c.space("accion",0),task,task)
        for idx in range(16):
            children=[nacer(genomes()[i],c.birth()) for i in indices]
            assert all(not weights(ch).any() for ch in children)
            cue=tuple(cues[idx])
            for ch in children:
                ch.begin_cue(cue)
            traces,_,tapes=grid_game(tickets[idx],cue,task,[view(ch,cue) for ch in children])
            assert all(np.array_equal(tapes[0],t) for t in tapes)
            for ch,tr in zip(children,traces,strict=True):
                ch.finish(tr)
            base=weights(children[0])
            ref=float(np.linalg.norm(base))
            norms=[]
            for ch,i in zip(children,indices,strict=True):
                w=weights(ch)
                np.testing.assert_allclose(w,2.**ARMS[i].dose*base,rtol=1e-11,atol=1e-12)
                norms.append(float(np.linalg.norm(w)))
            trials.append(dict(series=r,encounter=idx,reference=ref,norms=norms))
    nonzero=sum(s["reference"]>1e-12 for s in trials)
    if not nonzero:
        raise ValueError("el control de tasa carece de un gradiente medible")
    return dict(arms=[ARMS[i].name for i in indices],matched=len(trials),nonzero=nonzero,observations=trials)


def archive_paths():
    prior80=HERE.parent/"phase8_0"
    closure80=load_json(prior80/"artifacts/cierre.json")["files"]
    closure2=load_json(PREV/"artifacts/cierre.json")["files"]
    for b in range(5):
        path=paths(folder(DEVELOPMENT,"flechas",0),b)[0]
        assert closure80[str(path.relative_to(prior80))]==sha(path)
        yield "flechas_8_0",path,0
    for r in RUNS:
        for rep in (0,1):
            home=Cell("diagnostico",r,rep,0,0,rep%2).home()
            for b in range(5):
                path=home/f"b{b}.json.gz"
                assert closure2[str(path.relative_to(PREV))]==sha(path)
                yield "arena_R2",path,-2


def margin_probe():
    indices=[0]+[i for i,a in enumerate(ARMS) if a.gene=="margen"]
    labels=[ARMS[i].name for i in indices]
    grid=[(i/8,j/8,k/8,(8-i-j-k)/8) for i in range(9) for j in range(9-i) for k in range(9-i-j)]
    records=[]
    inspected={"flechas_8_0":0,"arena_R2":0}
    witnesses={}
    for source,path,slot in archive_paths():
        inspected[source]+=1
        checkpoint=read_group(path)["rows"][slot]["checkpoint"]
        child=Child.rehydrate(checkpoint)
        assert child.genome.genome_hash==genomes()[0].genome_hash
        if not child.member.body.heads[0].cold:
            continue
        twins=[Child(genomes()[i],child.birth_seed,Member.restore(child.member.snapshot()),
                     PublicCards(deepcopy(child.cards.snapshot()))) for i in indices]
        start=digest(child.snapshot())
        assert all(digest(t.snapshot())==start for t in twins)
        items=[]
        for cue in grid:
            if tuple(child.cards.last or ())==cue:
                continue
            decisions=[t.decision(cue) for t in twins]
            ops=[op.kind for op,_ in decisions]
            advantage=decisions[0][1]
            assert advantage is not None and all(v==advantage for _,v in decisions)
            assert all((op=="reactivar")==(advantage>t.rules.margin) for op,t in zip(ops,twins,strict=True))
            items.append(dict(cue=cue,advantage=float(advantage),actions=ops))
            for j in range(1,len(twins)):
                tag=source+"/"+labels[j]
                if ops[j]==ops[0] or tag in witnesses:
                    continue
                actual=[Child.rehydrate(twins[i].sealed()) for i in (0,j)]
                actions=[t.begin_cue(cue)["action"] for t in actual]
                bodies=[digest(t.member.snapshot()["body"]) for t in actual]
                assert [op[0] for op in actions]==[ops[0],ops[j]] and bodies[0]!=bodies[1]
                witnesses[tag]=dict(start=start,cue=cue,advantage=float(advantage),actions=actions,bodies=bodies)
        assert all(digest(t.snapshot())==start for t in twins)
        records.append(dict(source=source,path=str(path.relative_to(HERE.parent)),sha=sha(path),state=start,observations=items))
    summary={}
    for source in inspected:
        subset=[r for r in records if r["source"]==source]
        items=[x for r in subset for x in r["observations"]]
        summary[source]=dict(inspected=inspected[source],with_archive=len(subset),legal=len(items),
                             changed={labels[j]:sum(x["actions"][j]!=x["actions"][0] for x in items) for j in range(1,len(labels))})
    return dict(arms=labels,summary=summary,witnesses=witnesses,states=records)


def assess(registry):
    payload=dict(registry=registry,rate=rate_probe(),margin=margin_probe())
    commit(OUT/"mecanismos.json",payload)
    print(f"Control de tasa · {payload['rate']['nonzero']} gradientes observables de {payload['rate']['matched']}",flush=True)
    print("Margen ·",payload["margin"]["summary"],flush=True)
