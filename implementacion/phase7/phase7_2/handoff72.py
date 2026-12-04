"""Commit an isolated future judge and specify a clean newborn. No M8 game is executed in 7.2."""
from pathlib import Path
import secrets
from base72 import ROOT, OUT, PREV, sha, digest, newborn, load_json, save_json, worker_lock
from learner71 import Life

VAULT=ROOT.parent/".reserva_juez"/"m8"


def reserve():
    public=OUT/"reserva_m8.json"
    package=VAULT/"juego.py"
    offsets=VAULT/"semillas.json"
    with worker_lock(VAULT/"custodia.lock"):
        if not package.is_file():
            raise RuntimeError("falta el generador reservado en la custodia del proyecto")
        if not offsets.exists():
            if public.exists():
                raise RuntimeError("se perdió el secreto previamente comprometido")
            save_json(offsets,dict(version=1,seeds=[secrets.token_hex(16) for _ in range(256)]),exclusive=True)
        receipt=dict(game_sha256=sha(package),seeds_sha256=sha(offsets),interface="MorphoArena 1v1 / cuatro acciones",
                     role="M8",seeds=256,trained_or_scored_in_72=False)
        if public.exists():
            old=load_json(public)
            if any(old[k]!=v for k,v in receipt.items()):
                raise ValueError("custodia incompatible")
        else:
            save_json(public,receipt,exclusive=True)
    return public


def born_from(parent,birth_seed):
    """Carry only physical capacity and fixed genotype. No acquired coefficient enters the child."""
    m=Life.restore(parent)
    if m.option!="brujula":
        raise ValueError("genotipo no registrado para 7.2")
    return newborn(m.body.heads[0].capacity,birth_seed)


def recipe():
    target=OUT/"receta_nacimiento.json"
    if not target.exists():
        from league72 import checkpoint
        from base72 import ARENA
        parent=checkpoint("piloto",0,"din_archivo",12)["states"][1]
        second=checkpoint("piloto",0,"din_reciente",8)["states"][1]
        child=born_from(parent,729001)
        other=born_from(second,729001)
        assert digest(child.snapshot())==digest(other.snapshot()) and digest(parent)!=digest(second)
        assert child.age==0 and child.seen==0 and not child.memory and not child.router.prototypes
        assert all((m.common==0).all() and all((w==0).all() for w in m.live.values()) and not m.cold for m in child.body.heads)
        save_json(target,dict(parent_controlled_capacity=parent["body"][0]["capacity"],controller="R13 congelado",
                   decoder="brujula / 0,90",child_sha256=digest(child.snapshot()),different_parents=True,
                   persistent_examples=0,resident_branches=1,archived_branches=0,route=0,
                   regenerate="handoff72.born_from(parent_snapshot, birth_seed)",
                   prior_code_sha256=sha(PREV/"learner71.py"),arena_sha256=sha(ARENA/"arena70.py")))
    return target
