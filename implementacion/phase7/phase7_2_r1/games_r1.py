"""Two simultaneous 1v1 games. The cue game's public tensors carry no answer or opponent identity."""
from functools import lru_cache
import numpy as np
from arena72 import play, Neural
from learner71 import COMPASS, distribution
from policies70 import draws

STEPS = 40
OPPOSITE = np.array([2, 3, 0, 1])
FOLLOW, REVERSE = 0, 1
EYE = np.eye(4)

@lru_cache(maxsize=4096)
def cue_world(world, mix):
    # Generate independent arrows and the order of four public ten-tick instructions.
    rng = np.random.default_rng(world)
    arrows = rng.integers(4, size=STEPS, dtype=np.int8)
    order = rng.permutation(4)
    n_reverse = {"A":0, "B":3, "mixta":2}[mix]
    cues = np.repeat((order < n_reverse).astype(np.int8), 10)
    return arrows, cues

def cue_board(batch, mix):
    rows = [cue_world(t.world, mix) for t in batch]
    arrows, cues = (np.stack(x) for x in zip(*rows, strict=True))
    # Each seat labels directions in its own frame.
    seats = np.array([v.seat for v in batch])
    return (arrows + 2 * seats[:,None]) % 4, cues

def public_x(arrows, cues):
    x = np.zeros((*arrows.shape, 8))
    x[...,0] = 1.
    x[...,2:6] = EYE[arrows]
    x[...,6] = 1. - 2. * cues
    return x

def score_moves(arrows, cues, moves):
    target = np.where(cues == REVERSE, OPPOSITE[arrows], arrows)
    return moves == target

def randoms(keys):
    # Same addressed draws as calls to policies70.draws(keys,tick)[:,0], batched over time.
    ctr = (1 + 8*np.arange(STEPS)).astype(np.uint64)
    z = keys[:,None] + np.uint64(0x9E3779B97F4A7C15)*ctr
    z = (z ^ (z >> 30))*np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27))*np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> 31)) >> 11).astype(float)/2**53

def cue_actor(models, arrows, cues, keys, record=False):
    moves = np.empty(arrows.shape, dtype=np.int8)
    neural = [i for i, m in enumerate(models) if not isinstance(m, str)]
    u = randoms(keys)
    data = None
    if neural:
        ix = np.array(neural)
        net = Neural([models[i] for i in ix], keys[ix])
        x = public_x(arrows[ix], cues[ix])
        distance = np.abs(EYE[:2][None,:,None,:] - net.proto[:,None,:,:]).sum(-1)
        legal = np.arange(net.width) < net.count[:,None]
        nearest = np.where(legal[:,None,:],distance,np.inf).argmin(-1)
        row = np.arange(len(ix))[:,None]
        slot = nearest[row,cues[ix]]
        z = np.einsum("nti,ntij->ntj",x,net.w[row,slot])
        p = distribution(z,COMPASS)
        moves[ix] = (u[ix,:,None] >= p.cumsum(-1)[...,:-1]).sum(-1)
        if record:
            if len(ix) != len(models):
                raise ValueError("el focal debe ser entrenable")
            data = (x,z,p,net.tags[row,slot])
    for name in {m for m in models if isinstance(m,str)}:
        ix = np.array([i for i,m in enumerate(models) if isinstance(m,str) and m==name])
        a, c = arrows[ix], cues[ix]
        if name == "azar":
            moves[ix] = (u[ix]*4).astype(int)
        elif name == "seguir":
            moves[ix] = a
        elif name == "invertir":
            moves[ix] = OPPOSITE[a]
        elif name in ("informado","invertido","referencia"):
            requested = np.where(c == REVERSE, OPPOSITE[a], a)
            if name == "informado":
                moves[ix] = requested
            elif name == "invertido":
                moves[ix] = OPPOSITE[requested]
            else:
                moves[ix] = np.where(u[ix]<.55, requested, OPPOSITE[requested])
        else:
            raise ValueError(name)
    return moves, data

def cue_match(left,right,batch,mix,record=False):
    arrows, cues = cue_board(batch,mix)
    a, data = cue_actor(left,arrows,cues,np.array([v.actor for v in batch],dtype=np.uint64),record)
    other = OPPOSITE[arrows]
    b, _ = cue_actor(right,other,cues,np.array([v.rival for v in batch],dtype=np.uint64))
    correct = score_moves(arrows,cues,a)
    reward = correct.astype(np.int8) - score_moves(other,cues,b).astype(np.int8)
    margin = reward.sum(1)
    stats = np.column_stack([(correct & (cues==k)).sum(1) for k in (0,1)] + [(cues==k).sum(1) for k in (0,1)])
    histories = []
    if record:
        x,z,p,tags = data
        for i in range(len(a)):
            histories.append(dict(x=x[i],z=z[i],p=p[i],tag=tags[i],action=a[i],reward=reward[i],
                                  signature=EYE[cues[i]].mean(0)))
    return margin, histories, stats

def match(game,left,right,batch,mode,record=False):
    if game == "consigna":
        return cue_match(left,right,batch,mode,record)
    if game != "morpho":
        raise ValueError(game)
    result=play(left,right,batch,record=record)
    if record:
        margin,_,traces=result
        return margin,traces,None
    return result,[],None

def points(margin):
    return 50.*(1. + np.sign(margin))
