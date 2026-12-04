"""A complete public-development episode and its exactly reflected action tape."""
import json
import numpy as np
from arena70 import Arena, Layout, key
from audit70 import mirror_check, reflect_actions
from matches70 import Match, PAIRS
from policies70 import NAMES
from storage70 import OUT, ROOT, blocks, load_json, save_json, seeds_for
from neurodev_galaxy2.durability import atomic_text


def frame(arena, move=None):
    return dict(t=arena.step_index, pos=arena.pos[0].tolist(), food=np.argwhere(arena.food[0]).tolist(),
                score=arena.scores[0].tolist(), actions=arena.last_action[0].tolist(),
                reward=arena.reward[0].tolist(), pickups=[0,0] if move is None else move.collected[0].tolist(),
                collision=bool(move is not None and move.collision[0]), swap=bool(move is not None and move.swap[0]),
                contest=bool(move is not None and move.contested_food[0]),
                views=[v.tiles[0].tolist() for v in arena.observe()])


def build(version):
    panel="desarrollo"
    seed=seeds_for(panel)[0]
    roles=("patrulla_N","reactivo")
    row=PAIRS.index(tuple(NAMES.index(n) for n in roles))
    with np.load(blocks(panel,version)[0]) as f:
        held=f["actions"][row,0,0]
        expected=f["seat_stats"][row,0,0,:,0]
    layout=Layout.seeded([seed])
    game=Match(layout,roles,[seed],0)
    reflected=Arena(layout.mirrored())
    data=[]
    for m,names in ((game.arena,roles),(reflected,roles[::-1])):
        data.append(dict(players=list(names),walls=np.argwhere(m.layout.walls[0]).tolist(),frames=[frame(m)]))
    mirror_check(game.arena,reflected)
    for saved in held:
        acts=game.actions()
        assert int(saved)==acts[0,0]+4*acts[0,1]
        x=game.arena.step(acts);y=reflected.step(reflect_actions(acts))
        mirror_check(game.arena,reflected)
        data[0]["frames"].append(frame(game.arena,x))
        data[1]["frames"].append(frame(reflected,y))
    np.testing.assert_array_equal(game.arena.scores[0],expected)
    return dict(panel=panel,map_index=0,leg=0,seed_hex=f"{seed:016x}",selection="primera realización pública, parejas fijadas",
                size=game.arena.size, horizon=game.arena.horizon, scenario=layout.pack(), boards=data)


def write_replay(version):
    path=OUT/"replay.json";dest=OUT/"replay.html"
    content=build(version)
    save_json(path,content)
    raw=json.dumps(content,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    template=(ROOT/"replay.template.html").read_text()
    if template.count("__MATCH_DATA__")!=1:
        raise ValueError("invalid replay template")
    atomic_text(dest,template.replace("__MATCH_DATA__",raw))
    return path,dest
