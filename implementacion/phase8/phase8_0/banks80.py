"""Bancos públicos con sorteos externos emparejados. El jugador sólo recibe observaciones."""
from functools import lru_cache
import hashlib

import numpy as np

from arena72 import Side, field, play, ticket
from birth80 import Child
from cues_r3 import arrows, context, practice_input, sample
from design_r3 import TASKS, case, seed
from games_r1 import randoms
from learner71 import COMPASS, distribution
from world71 import PublicReader, view_seats

BANKS = ("flechas", "morpho")
PILOT = "tt1-8.0-piloto-v1"
DEVELOPMENT = "tt1-8.0-integridad-v1"
CUTS = (0, 4, 16, 48, 96)
PAIRS = 8
NAMES = ("patrulla_N", "patrulla_S", "recolector")
PROBE = 8


def program(panel, unit):
    return tuple(TASKS.index(name) for name in case(panel, unit)["order"])


def view(child, cue=None):
    weights, prototypes, initial, tags = child.member.views()
    slot = initial if cue is None else int(np.abs(prototypes - cue).sum(1).argmin())
    # El adaptador compromete una sola ruta durante la partida completa.
    return dict(weights=[weights[slot].tolist()], prototypes=[prototypes[slot].tolist()],
                initial=0, tags=[int(tags[slot])])


def preview(child, cue):
    if cue is None:
        return view(child)
    if tuple(cue) != child.cards.last and child.member.body.heads[0].cold:
        op, _ = child.decision(tuple(cue))
        if op.kind == "reactivar":
            twin = Child.rehydrate(child.sealed())
            twin.begin_cue(cue)
            return view(twin, cue)
    return view(child, cue)


def array_hash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(a.tobytes()).hexdigest()


def score_record(margins, seats, actor_actions):
    margins, seats = np.asarray(margins), np.asarray(seats)
    points = 100 * (margins > 0) + 50 * (margins == 0)
    return dict(score=float(points.mean()), seats=[float(points[seats == s].mean()) for s in (0, 1)],
                wins=int((margins > 0).sum()), ties=int((margins == 0).sum()), n=len(margins),
                margins=margins.tolist(), action_sha=array_hash(np.asarray(actor_actions, dtype=np.uint8)))


def arrow_policy(model, x):
    z = x @ np.asarray(model["weights"][0]) + x[..., 1, None]
    return z, distribution(z, COMPASS)


def arrow_game(panel, unit, block, e, task, models):
    arrow, actor_draws, rival_draws = practice_input(panel, unit, 0, block, e)
    signals, features, truth = context(panel, unit)
    x = features[task, arrow]
    rival_correct = rival_draws < .55
    traces = []
    for model in models:
        z, p = arrow_policy(model, x)
        action = sample(p, actor_draws)
        reward = (action == truth[task, arrow]).astype(np.int8) - rival_correct.astype(np.int8)
        traces.append(dict(x=x, z=z, p=p, action=action, reward=reward,
                           tag=np.full(len(x), model["tags"][0]), signature=signals[task]))
    return traces


def arrow_exam(panel, unit, block, cut, task, children):
    # Un mismo conjunto de mapas, aciertos del rival y números de acción por brazo.
    name = ("examen-8.0", block, cut, task)
    batch = [ticket(panel, unit, name, p, s) for p in range(PAIRS) for s in (0, 1)]
    seats = np.array([t.seat for t in batch])
    a = np.stack([(arrows(t.world) + 2 * t.seat) % 4 for t in batch])
    u, v = (randoms(np.array([getattr(t, k) for t in batch], dtype=np.uint64)) for k in ("actor", "rival"))
    sig, x, truth = context(panel, unit)
    records = []
    for child in children:
        model = preview(child, sig[task])
        _, p = arrow_policy(model, x[task])
        action = sample(p[a], u)
        correct = action == truth[task, a]
        record = score_record(correct.sum(1) - (v < .55).sum(1), seats, action)
        record["accuracy"] = float(100 * p[np.arange(4), truth[task]].mean())
        records.append(record)
    return records


def survey_on(arena, batch, names, steps=PROBE, keep_history=False):
    """Separación del examinador. El lector sólo recibe la ventana local del explorador."""
    seats = np.array([v.seat for v in batch])
    reader = PublicReader(len(seats))
    actor = Side(["azar"] * len(batch), np.array([v.actor for v in batch], dtype=np.uint64), None)
    rivals = Side(names, np.array([v.rival for v in batch], dtype=np.uint64), None)
    history = []
    for _ in range(steps):
        observations = arena.observe()
        local = view_seats(observations, seats)
        x = reader.read(local)
        a, _ = actor.choose(local)
        b, _ = rivals.choose(view_seats(observations, 1 - seats))
        if keep_history:
            history.append((local.tiles.copy(), local.reward.copy(), local.previous_action.copy(), x.copy(), a.copy()))
        arena.step(np.column_stack((np.where(seats, b, a), np.where(seats, a, b))))
    return reader.signature(), history


@lru_cache(maxsize=64)
def grid_inputs(panel, unit, block, cut, task, practice=False):
    # Dos juegos independientes sorteados para el mismo contexto conocido por el simulador.
    stream = "practica" if practice else "examen"
    pairs = 48 if practice else PAIRS
    def addressed(component):
        stream_key = (stream, component, block, cut, task)
        return [ticket(panel, unit, stream_key, p, s) for p in range(pairs) for s in (0, 1)]
    judged, scouts = addressed("juego"), addressed("observacion")
    if {v.world for v in judged} & {v.world for v in scouts}:
        raise ValueError("colisión entre mapas de observación y juego")
    cues, _ = survey_on(field(scouts, "normal"), scouts, [NAMES[task]] * len(scouts))
    return judged, cues


def grid_game(batch_item, cue, task, models):
    batch = [batch_item] * len(models)
    margins, tapes, traces = play(models, [NAMES[task]] * len(models), batch, record=True)
    for trace in traces:
        trace["signature"] = np.asarray(cue)
    return traces, margins, tapes


def grid_exam(panel, unit, block, cut, task, children, blind=False):
    batch, cues = grid_inputs(panel, unit, block, cut, task)
    models = []
    for child in children:
        by_cue = {}
        for cue in cues:
            key = None if blind else tuple(map(float, cue))
            if key not in by_cue:
                by_cue[key] = preview(child, key)
            models.append(by_cue[key])
    margins, tapes = play(models, [NAMES[task]] * len(models), batch * len(children), tape=True)
    seats = np.array([v.seat for v in batch])
    n = len(batch)
    return [score_record(margins[i:i+n], seats, tapes[i:i+n] % 4) for i in range(0, len(models), n)]
