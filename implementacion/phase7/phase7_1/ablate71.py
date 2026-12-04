"""Public twins block a single whole transaction from a matched physical state."""
import numpy as np
from base71 import OUT, parallel, digest, save_json, load_json
from learner71 import Life
from game71 import play, points


def audit_life(i):
    panel = "piloto"
    head = OUT/"vidas"/panel/f"{i:03d}"
    judge = load_json(head/"juicio.json")
    b = judge["roster"]["B"]
    logs = head/"bloques"
    data = []
    for start in range(0,32,4):
        parent = "dinamico_A_04" if not start else f"dinamico_B_{start-4:02d}"
        old = load_json(logs/(parent+".json"))
        agent = Life.restore(old["state"])
        for ep in range(start,start+3):
            agent.update(play(agent,b,panel,i,"transferencia",1,episode=ep))
        shadow = Life.restore(agent.snapshot())
        trace = play(agent,b,panel,i,"transferencia",1,episode=start+3)
        shadow.update(trace,structure=False)
        action = agent.update(trace)["decision"]
        actual = load_json(logs/f"dinamico_B_{start:02d}.json")
        assert digest(agent.snapshot()) == digest(actual["state"])
        effects = []
        for count in (0,4):
            for m in (agent, shadow):
                for e in range(count):
                    m.update(play(m,b,panel,i,f"bloqueo_{start}",1,episode=e),structure=False)
            scores = [points(play(m,b,panel,i,f"examen_bloqueo_{start}",8)).mean() for m in (agent,shadow)]
            effects.append(float(scores[0]-scores[1]))
        data.append(dict(life=i,episode=start+4,op=action["op"],removal=action["removal"],protect=action["protect"],
                         effect_now=effects[0],effect_four=effects[1]))
    return data


def developmental():
    dest = OUT/"bloqueos.json"
    if dest.exists():
        return
    rows = sum(parallel(audit_life,list(range(8)),8),[])
    groups = {}
    for k in ("grow","reuse","wake","prune","park","protect"):
        r = [v for v in rows if k in (v["op"],v["removal"]) or k=="protect" and v["protect"]]
        groups[k] = dict(n=len(r),lives=len({v["life"] for v in r}),
                         immediate=float(np.mean([v["effect_now"] for v in r])) if r else None,
                         four=float(np.mean([v["effect_four"] for v in r])) if r else None)
    save_json(dest,dict(rows=rows,groups=groups))
