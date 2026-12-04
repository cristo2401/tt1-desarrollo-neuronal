"""Single simulation path for training, immutable paired probes and the scripted reference."""
import numpy as np
from policies70 import Player, draws
from learner71 import distribution
from world71 import Opponent, PublicReader, batch, view_seats


def play(model, opponent, panel, life, stream, pairs, *, episode=None, terrain="estandar", device="cpu"):
    arena, seats, actor_rng, other_rng = batch(panel, life, stream, pairs, episode=episode, terrain=terrain)
    other = Opponent(opponent, other_rng)
    scripted = isinstance(model, str)
    if device == "cuda":
        if scripted or episode is not None:
            raise ValueError("perfil CUDA reservado a inferencia")
        from gpu71 import CudaActor
        gpu = CudaActor(model, arena.batch)
    if scripted:
        actor = Player(model, actor_rng)
    else:
        reader = PublicReader(arena.batch)
        weights, prototypes, initial, tags = model.views()
        tags = np.asarray(tags)
        slot = np.full(arena.batch, initial)
    trace = {k: [] for k in ("x", "z", "p", "tag", "action", "reward")}
    rows = np.arange(arena.batch)
    for tick in range(arena.horizon):
        views = arena.observe()
        obs = view_seats(views, seats)
        rival = other.choose(view_seats(views, 1-seats))
        if scripted:
            action = actor.choose(obs)
        elif device == "cuda":
            p = gpu.probabilities(obs)
            action = (draws(actor_rng,tick)[:,0,None] >= p.cumsum(1)[:,:-1]).sum(1)
        else:
            x = reader.read(obs)
            if tick == 7 and len(tags) > 1:
                d = np.abs(reader.signature()[:, None] - prototypes).sum(axis=2)
                slot = d.argmin(axis=1)
            z = x @ weights[0] if len(tags) == 1 else np.einsum("ni,nij->nj", x, weights[slot])
            z = z + x[:, 1, None]
            p = distribution(z, model.code)
            u = draws(actor_rng, tick)[:, 0]
            action = (u[:, None] >= p.cumsum(axis=1)[:, :-1]).sum(1)
        joint = np.empty((arena.batch, 2), dtype=np.int8)
        joint[rows, seats], joint[rows, 1-seats] = action, rival
        move = arena.step(joint)
        if episode is not None and not scripted:
            for key, val in (("x", x[0]), ("z", z[0]), ("p", p[0]), ("tag", tags[slot[0]]),
                             ("action", action[0]), ("reward", move.reward[0, seats[0]])):
                trace[key].append(val)
    diff = arena.scores[rows, seats] - arena.scores[rows, 1-seats]
    if episode is None or scripted:
        return diff
    trace = {k: np.array(v) for k, v in trace.items()}
    trace["signature"] = reader.signature()[0]
    assert trace["reward"].sum() == diff[0]
    return trace


def points(diff):
    return 50. * (1. + np.sign(diff))
