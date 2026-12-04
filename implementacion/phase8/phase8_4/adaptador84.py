"""Integración de la transición comprometida. El actor observa sólo el canal público."""
import base64
from functools import lru_cache
from hashlib import sha256
import importlib.util

import numpy as np
from arena70 import Layout
from arena72 import Side,Ticket
from banks80 import preview,survey_on,view
from base72 import digest,load_json,sha
from diseno81 import commit
from world71 import view_seats
from diseno84 import HERE,OUT,VAULT,integrity,registered
from vida84 import consume,exam_record,stream


def seal_adapter():
    opening=load_json(OUT/"apertura.json")
    assert opening["registry"]==registered()
    receipt=integrity()
    return commit(OUT/"juez.json",dict(opening=sha(OUT/"apertura.json"),game=receipt["game_sha256"],
                code=sha(HERE/"adaptador84.py"),integration=sha(HERE/"INTEGRACION.md"),
                official_complete=True,distinct_rule=True,distinct_demand=True))


def integration_stamp():
    row=load_json(OUT/"juez.json")
    assert row["opening"]==sha(OUT/"apertura.json") and row["code"]==sha(HERE/"adaptador84.py")
    assert row["integration"]==sha(HERE/"INTEGRACION.md")
    assert row["game"]==integrity()["game_sha256"] and load_json(OUT/"apertura.json")["registry"]==registered()
    return sha(OUT/"juez.json")


@lru_cache(maxsize=1)
def official():
    integration_stamp()
    spec=importlib.util.spec_from_file_location("juez_m8_comprometido",VAULT/"juego.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ReservedGame


def seeds():
    integrity()
    values=load_json(VAULT/"semillas.json")["seeds"]
    assert len(values)==len(set(values))==256
    return values


def build_layout(rows,column):
    values=[r[column] for r in rows]
    unique=list(dict.fromkeys(values))
    index={v:i for i,v in enumerate(unique)}
    return Layout.seeded([int(v,16) for v in unique]).take([index[v] for v in values])


def tape_string(tapes):
    return base64.b64encode(np.ascontiguousarray(tapes,dtype=np.uint8).tobytes()).decode("ascii")


def play_game(layout,seats,actors,rivals,actor_keys,rival_keys,training):
    env=official()(layout)
    rows=np.arange(env.batch)
    left=Side(actors,actor_keys,None)
    right=Side(rivals,rival_keys,None)
    data=[]; actions=[]
    gross=np.zeros((env.batch,2),np.int32)
    for _ in range(env.horizon):
        obs=env.observe()
        a,tr=left.choose(view_seats(obs,seats),training)
        b,_=right.choose(view_seats(obs,1-seats))
        joint=np.column_stack((np.where(seats,b,a),np.where(seats,a,b)))
        old_food=env.food.copy()
        result=env.step(joint)
        gross+=old_food[rows[:,None],env.pos[...,0],env.pos[...,1]]
        actions.append((a+4*b).astype(np.uint8))
        if training:
            data.append((*tr,result.reward[rows,seats]))
    trace=[]
    if training:
        cols=[np.array(v) for v in zip(*data,strict=True)]
        for j in rows:
            trace.append({name:col[:,j] for name,col in zip(("x","z","p","tag","action","reward"),cols,strict=True)})
    def orient(scores):
        return np.column_stack((scores[rows,seats],scores[rows,1-seats]))
    points=orient(env.scores)
    margins=points[:,0]-points[:,1]
    if training:
        np.testing.assert_array_equal([t["reward"].sum() for t in trace],margins)
    return margins,np.array(actions).T,trace,orient(gross),points


class Judge:
    def __init__(self,bank,p,side):
        self.banks=[stream(bank,p,side,exam) for exam in (False,True)]
        self.layouts=[]; self.cues=[]
        for rows in self.banks:
            self.layouts.append(build_layout(rows,"seed"))
            scout=official()(build_layout(rows,"scout_seed"))
            tickets=[Ticket(int(r["scout_seed"],16),r["seat"],r["scout_actor"],r["scout_opponent"]) for r in rows]
            cues,_=survey_on(scout,tickets,[r["rival"] for r in rows])
            self.cues.append([tuple(map(float,c)) for c in cues])

    def practice(self,children,active,e):
        row=self.banks[0][e]; cue=self.cues[0][e]
        events=[c.begin_cue(cue) if a else None for c,a in zip(children,active,strict=True)]
        models=[view(c,cue) if a else preview(c,cue) for c,a in zip(children,active,strict=True)]
        ix=np.full(len(children),e)
        scored,tapes,traces,gross,points=play_game(self.layouts[0].take(ix),np.full(len(ix),row["seat"]),models,
              [row["rival"]]*len(ix),np.full(len(ix),row["actor"],dtype=np.uint64),
              np.full(len(ix),row["opponent"],dtype=np.uint64),True)
        rec=consume(children,active,traces,cue,events,scored,tapes)
        rec.update(actions=tape_string(tapes),gross=gross.tolist(),points=points.tolist())
        return rec

    def exam(self,children):
        rows=self.banks[1]
        rec=dict(margins=[],tapes=[],actions=[],gross=[],points=[])
        for start in range(0,len(children),8):
            group=children[start:start+8]
            batch=rows*len(group)
            models=[]
            for c in group:
                by_cue={cue:preview(c,cue) for cue in set(self.cues[1])}
                models.extend(by_cue[q] for q in self.cues[1])
            scored,tapes,_,gross,points=play_game(self.layouts[1].take(np.tile(np.arange(32),len(group))),
                np.array([r["seat"] for r in batch]),models,[r["rival"] for r in batch],
                np.array([r["actor"] for r in batch],dtype=np.uint64),
                np.array([r["opponent"] for r in batch],dtype=np.uint64),False)
            raw=exam_record(scored,tapes,len(group))
            for k in raw:
                rec[k].extend(raw[k])
            rec["actions"].extend(tape_string(t) for t in tapes.reshape(len(group),32,-1))
            for k,v in (("gross",gross),("points",points)):
                rec[k].extend(v.reshape(len(group),32,2).sum(1).tolist())
        return rec


def engine_for(p,side):
    return Judge(seeds(),p,side)
