"""Commit all public trajectories, then encode and open the two external judges."""
from functools import lru_cache
import numpy as np
from campaign_r8 import seal,tree
from common53 import ROOT,ART,N,PANELS,check
from life53 import CAPS,METHODS,MODES,environment,follow,judge_targets
from analysis53 import name,score_track,summarize
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from risk53 import policy
from sensors53 import OUT as SENSORS,encode_all
from sensor_entry53 import enable
from train_r12 import parallel

SOURCE=("PROTOCOL.md","run.sh","common53.py","anatomy53.py","life53.py","sensors53.py","sensor_entry53.py",
        "risk53.py","analysis53.py","campaign53.py","test53.py")


@lru_cache(maxsize=2)
def public(panel,life):return environment(panel,life)


@lru_cache(maxsize=2)
def judges(panel,life):return judge_targets(panel,life)


def decide(job):
    p,i,c,mode=job
    path=ART/"decisions"/name(*job)
    if path.exists():
        load_json(path);return
    env=public(p,i);adn=policy()
    arms={m:follow(env,m,c,mode,adn) for m in METHODS}
    save_json(path,dict(panel=p,life=i,capacity=c,mode=mode,arms=arms))


def assess(job):
    p,i,c,mode=job
    path=ART/"scores"/name(*job)
    if path.exists():
        load_json(path);return
    tasks=judges(p,i);env=public(p,i)
    decision=load_json(ART/"decisions"/name(*job))
    results={m:score_track(t,tasks,env[1],mode) for m,t in decision["arms"].items()}
    save_json(path,dict(panel=p,life=i,capacity=c,mode=mode,arms=results))


def run():
    with worker_lock(ART/".campaign.lock"):
        enable()
        check(SENSORS/"fit_seal.json");check(ART/"risk"/"complete.json")
        design=ART/"design.json"
        seal(design,[ROOT/f for f in SOURCE]+[SENSORS/"fit_seal.json",SENSORS/"kernel.json",ART/"risk"/"complete.json"])
        end=ART/"complete.json"
        if end.exists():
            check(end);print("Campaña 5.3 verificada.",flush=True);return
        jobs=[(p,i,c,m) for i in range(N) for p in PANELS for c in CAPS for m in MODES]
        frozen=ART/"decisions_seal.json"
        if not frozen.exists():
            parallel(decide,jobs);seal(frozen,[design,*tree(ART/"decisions")])
        check(frozen);print("Decisiones, tres recorridos y controles congelados.",flush=True)
        encode_all(private=True)
        parallel(assess,jobs)
        summarize()
        seal(end,[design,frozen,SENSORS/"judges_seal.json",ART/"summary.json",*tree(ART/"scores")]);check(end)
        print("GALAXY.5.3 terminada.",flush=True)


if __name__=="__main__":
    run()
