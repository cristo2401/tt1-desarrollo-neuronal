"""La misma física de dos asientos sirve para rivales scriptados y fenotipos publicados."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np
from arena72 import field, play, ticket
from banks80 import preview, survey_on, view
from base72 import digest, sha, worker_lock
from birth80 import Child
from design82 import CUTS, FIELDS
from diseno81 import commit
from retorno_r4 import NoWake
from vidas_r4 import checked_summary, checkpoint
from vida81 import count_event


@dataclass
class Unit:
    world: object
    genes: list
    modes: list
    rivals: list


@lru_cache(maxsize=768)
def deck(address, phase, pos, cut, role, pairs):
    return tuple(ticket(address,0,(phase,pos,cut,role),p,s) for p in range(pairs) for s in (0,1))


def inputs(address, phase, pos, cut, role, pairs, rival):
    batch=deck(address,phase+"/juego",pos,cut,role,pairs)
    scouts=deck(address,phase+"/observacion",pos,cut,role,pairs)
    cues,_=survey_on(field(scouts,"normal"),scouts,[rival]*len(scouts))
    return batch,[tuple(x) for x in cues]


def births(units):
    return [[(NoWake if m=="apagado" else Child)(g,u.world.birth()) for g,m in zip(u.genes,u.modes,strict=True)] for u in units]


def recover(units, rows):
    offset=0
    group=[]
    for u in units:
        group.append([(NoWake if m=="apagado" else Child).rehydrate(rows[offset+j]["checkpoint"]) for j,m in enumerate(u.modes)])
        offset+=len(u.modes)
    assert offset==len(rows)
    return group


def assess_groups(groups, address, rivals, phase, pos, cut, roles, pairs=8):
    """Cada candidato comparte mapas, asientos y ruido con sus gemelos de la misma unidad."""
    records=[]
    for group,addr,rival,role in zip(groups,address,rivals,roles,strict=True):
        batch,cues=inputs(addr,phase,pos,cut,role,pairs,rival)
        lhs=[]
        for ch in group:
            by_cue={c:preview(ch,c) for c in set(cues)}
            lhs.extend(by_cue[c] for c in cues)
        margins,tape=play(lhs,[rival]*len(lhs),list(batch)*len(group),tape=True)
        m=margins.reshape(len(group),len(batch))
        actions=tape.reshape(len(group),len(batch),-1)
        for v,a in zip(m,actions,strict=True):
            records.append(dict(margins=v.astype(int).tolist(), action_sha=sha256(a.tobytes()).hexdigest()))
    return records


def points(margins):
    return np.mean((np.sign(margins)+1)*50,axis=-1)


def life_block(units, groups, pos):
    roles=[u.world.visits()[pos] for u in units]
    addr=[u.world.address() for u in units]
    rival=[u.rivals[i]["model"] for u,i in zip(units,roles,strict=True)]
    flat=[ch for group in groups for ch in group]
    active=[m!="congelado" for u in units for m in u.modes]
    starts=[digest(ch.sealed()) for ch in flat]
    schedules=[inputs(a,"practica",pos,-1,i,48,op) for a,i,op in zip(addr,roles,rival,strict=True)]
    right=[op for group,op in zip(groups,rival,strict=True) for _ in group]
    events=[Counter() for ch in flat]
    tapes=[sha256() for ch in flat]
    assessments=[]
    witness=None
    for e in range(97):
        if e in CUTS:
            targets=[roles] if (pos,e)!=(4,96) else [[i]*len(units) for i in range(3)]
            for requested in targets:
                rivals=[u.rivals[i]["model"] for u,i in zip(units,requested,strict=True)]
                scores=assess_groups(groups,addr,rivals,"examen",pos,e,requested)
                assessments.append(dict(cut=e, roles=requested, records=scores))
        if e==96:
            break
        left,batch,cues=[],[],[]
        for group,u,(tickets,obs) in zip(groups,units,schedules,strict=True):
            cue=obs[e]
            for ch,mode in zip(group,u.modes,strict=True):
                idx=len(left)
                if mode!="congelado":
                    count_event(events[idx],ch.begin_cue(cue),ch.rules.margin)
                left.append(view(ch,cue))
                batch.append(tickets[e])
                cues.append(cue)
        margins,tape,traces=play(left,right,batch,record=True)
        if e==0:
            witness=dict(tapes=[row.tobytes().hex() for row in tape], margins=margins.tolist())
        for j,(ch,tr) in enumerate(zip(flat,traces,strict=True)):
            tr["signature"]=np.asarray(cues[j])
            if active[j]:
                count_event(events[j],ch.finish(tr),ch.rules.margin)
            tapes[j].update(tape[j].tobytes())
    rows=[]
    for j,ch in enumerate(flat):
        state=ch.sealed()
        h=ch.member.body.heads[0]
        assert ch.pending is None and ch.member.age==(pos+1)*96*int(active[j])
        assert len(h.live)<=2 and len(h.cold)<=1
        rows.append(dict(checkpoint=state, start=starts[j], end=digest(state), tape=tapes[j].hexdigest(),
                         events=dict(events[j]), archive=len(h.cold)))
    return dict(pos=pos,roles=roles,rivals=[u.rivals[i]["sha"] for u,i in zip(units,roles,strict=True)],
                witness=witness,exams=assessments,rows=rows)


def extract(units, blocks):
    result=[]
    offset=0
    times=np.asarray(CUTS)
    for batch,u in enumerate(units):
        visits=np.asarray(u.world.visits())
        for slot in range(len(u.genes)):
            idx=offset+slot
            curves=[]
            for pos, exams in enumerate(blocks):
                seq=[points(x["records"][idx]["margins"]) for x in exams if x["roles"][batch]==visits[pos]]
                assert len(seq)==len(CUTS)
                curves.append(seq)
            y=np.asarray(curves)
            areas=np.trapezoid(y,times,axis=1)/96
            per_role=[areas[visits==r].mean() for r in range(3)]
            end=[points(x["records"][idx]["margins"]) for x in blocks[-1] if x["cut"]==96]
            assert len(end)==3
            competent=y[:3]>=60
            twice=competent[:,1:] & competent[:,:-1]
            lag=np.where(twice.any(1),times[1:][twice.argmax(1)],96)
            early=np.trapezoid(y[:,:3],times[:3],axis=1)/24
            metrics=[np.mean(per_role),areas.mean(),y[0,0],early.mean(),np.mean(end),
                     np.delete(end,visits[-1]).mean(),lag.mean(),100*twice.any(1).mean(),min(per_role)]
            result.append(dict(metrics=list(map(float,metrics)), by_rival=list(map(float,per_role))))
        offset+=len(u.genes)
    return result


def run_lives(folder, units, source):
    from base72 import load_json
    ids=[dict(world=u.world.__dict__,genes=[g.to_dict() for g in u.genes],modes=u.modes,
              opponents=[(v["id"],v["sha"]) for v in u.rivals]) for u in units]
    stamp=digest([source,ids])
    with worker_lock(folder/"lote.lock"):
        tags=[f"b{n}" for n in range(5)]
        completed=checked_summary(folder,stamp,tags)
        if completed:
            return load_json(completed)
        groups=births(units)
        previous=None
        records=[]
        for pos,tag in enumerate(tags):
            expected=[digest(ch.sealed()) for group in groups for ch in group]
            raw,previous=checkpoint(folder,tag,stamp,previous,lambda:life_block(units,groups,pos))
            assert raw["pos"]==pos and [r["start"] for r in raw["rows"]]==expected
            groups=recover(units,raw["rows"])
            records.append(raw["exams"])
        out=dict(contract=stamp,source=source,chain=previous,fields=FIELDS,units=ids,
                 rows=extract(units,records))
        commit(folder/"resumen.json",out)
        return out
