"""Independent transition oracle, replay, hidden-information and campaign audits."""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
from arena70 import (Arena, Layout, FOOD, OPPONENT, RADIUS, REFLECT_ACTION, key)
from matches70 import GAME_FIELDS, SEAT_FIELDS, Match, PAIRS, play
from policies70 import NAMES, Player
from storage70 import (ROOT, OUT, SIZES, block_path, blocks, check, layout_hashes, load_json,
                       parallel, save_json, seal, seeds_for, sim_version)


def same_view(a, b):
    assert a.step == b.step and a.horizon == b.horizon
    for field in ("tiles", "previous_action", "reward"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def fingerprint():
    seeds = [key("technical new process", j) for j in range(5)]
    match = Match(Layout.seeded(seeds), ("reactivo", "cauta_S"), seeds, 0)
    h = hashlib.sha256()
    while not match.arena.done:
        for v in match.arena.observe():
            h.update(v.tiles.tobytes()); h.update(v.reward.tobytes()); h.update(v.previous_action.tobytes())
        a = match.actions()
        h.update(a.astype("i1").tobytes())
        match.arena.step(a)
    h.update(json.dumps(match.snapshot(), sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def batch_and_restart():
    seeds = [key("technical batch", j) for j in range(6)]
    layout = Layout.seeded(seeds)
    m = Match(layout, ("cauta_N", "reactivo"), seeds, 1)
    # Vary batch shape and order, keeping scenario and actor streams fixed.
    ids = [5, 0, 4, 1, 3, 2]
    singles = [Match(layout.take([j]), ("cauta_N", "reactivo"), [seeds[j]], 1) for j in ids]
    restarted = None
    for t in range(m.arena.horizon):
        if t == 19:
            from tempfile import TemporaryDirectory
            with TemporaryDirectory() as tmp:
                f = Path(tmp) / "checkpoint.json"
                save_json(f, m.snapshot())
                restarted = Match.restore(load_json(f))
                assert restarted.snapshot() == m.snapshot()
        a = m.actions()
        if restarted:
            for v, v2 in zip(m.arena.observe(), restarted.arena.observe(), strict=True):
                same_view(v, v2)
            np.testing.assert_array_equal(restarted.actions(), a)
            restarted.arena.step(a)
        for j, s in zip(ids, singles, strict=True):
            for seat, v in enumerate(m.arena.observe()):
                sv = s.arena.observe()[seat]
                np.testing.assert_array_equal(v.tiles[j], sv.tiles[0])
                assert v.previous_action[j] == sv.previous_action[0] and v.reward[j] == sv.reward[0]
            sa = s.actions()
            np.testing.assert_array_equal(a[j], sa[0])
            s.arena.step(sa)
        m.arena.step(a)
        if restarted:
            assert restarted.snapshot() == m.snapshot()
        for j, s in zip(ids, singles, strict=True):
            for attr in ("scores", "food", "pos", "reward"):
                np.testing.assert_array_equal(getattr(m.arena, attr)[j], getattr(s.arena, attr)[0])
    chk = fingerprint()
    fresh = subprocess.check_output([sys.executable, "-B", str(ROOT/"audit70.py"), "fingerprint"], text=True).strip()
    assert chk == fresh
    return dict(scalar_episode_steps=len(seeds)*m.arena.horizon, checkpoint_at=19,
                restored_steps=m.arena.horizon-19, fresh_process_sha256=chk)


def reflect_actions(actions):
    return REFLECT_ACTION[np.asarray(actions)[:, ::-1]]


def mirror_check(a, b):
    np.testing.assert_array_equal(a.layout.walls[:, :, ::-1], b.layout.walls)
    np.testing.assert_array_equal(a.food[:, :, ::-1], b.food)
    np.testing.assert_array_equal(a.scores[:, ::-1], b.scores)
    expected = a.pos[:, ::-1].copy()
    expected[..., 1] = a.size - 1 - expected[..., 1]
    np.testing.assert_array_equal(expected, b.pos)
    assert a.step_index == b.step_index and a.done == b.done
    for va, vb in zip(a.observe(), b.observe()[::-1], strict=True):
        np.testing.assert_array_equal(va.tiles[..., ::-1], vb.tiles)
        np.testing.assert_array_equal(va.reward, vb.reward)
        prev = np.where(va.previous_action < 0, -1, REFLECT_ACTION[va.previous_action])
        np.testing.assert_array_equal(prev, vb.previous_action)


def mirror_trials():
    seeds = list(range(31))
    l = Layout.seeded(seeds)
    # Also an asymmetric counterfactual map: transforming a map is stronger than replaying a symmetric one.
    l.walls[:, 0, 0] = True
    l.pulses[7, :, 0, 1] = True
    a, b = Arena(l), Arena(l.mirrored())
    random = np.random.default_rng(70218)
    mirror_check(a, b)
    for _ in range(a.horizon):
        actions = random.integers(4, size=(a.batch, 2))
        x, y = a.step(actions), b.step(reflect_actions(actions))
        for attr in ("collision", "swap", "contested_food"):
            np.testing.assert_array_equal(getattr(x, attr), getattr(y, attr))
        np.testing.assert_array_equal(x.collected[:, ::-1], y.collected)
        mirror_check(a, b)
    return a.horizon*a.batch


def visibility_trials():
    n, size = 1, 9
    base = Layout(np.zeros((n,size,size),bool), np.array([[[4,2],[4,8]]], dtype=np.int16),
                  np.zeros((7,n,size,size),bool))
    base.pulses[0, 0, 1, 7] = True
    changes = ("hidden_food", "hidden_opponent", "hidden_wall", "future_pulse")
    where = []
    for change in changes:
        copy = Layout.unpack(base.pack())
        if change == "hidden_food":
            copy.pulses[0,0,1,7] = False; copy.pulses[0,0,7,7] = True
        elif change == "hidden_opponent":
            copy.starts[0,1] = [6,8]
        elif change == "hidden_wall":
            copy.walls[0,0,8] = True
        else:
            copy.pulses[4,0,7,6] = True
        left, right = Arena(base), Arena(copy)
        actors = [(Player(name,[71]), Player(name,[71])) for name in NAMES]
        for t in range(7):
            a, b = left.observe()[0], right.observe()[0]
            same_view(a, b)
            for p, q in actors:
                np.testing.assert_array_equal(p.choose(a), q.choose(b))
                assert p.snapshot()==q.snapshot()
            if t < 6:
                tape = np.array([[0 if t % 2 == 0 else 2, 1]])
                left.step(tape); right.step(tape)
        where.append(change)
    # Crossing the boundary, positive controls and tamper isolation of returned buffers.
    a, b = Arena(base), Arena(base)
    b.food[0,2,4] = True
    v, w = a.observe()[0], b.observe()[0]
    assert np.count_nonzero(v.tiles != w.tiles)==1 and w.tiles[0,0,4] & FOOD
    b.pos[0,1] = [4,4]
    assert b.observe()[0].tiles[0,2,4] & OPPONENT
    before = b.snapshot()
    view = b.observe()[0]; view.tiles.fill(0); view.reward.fill(7); view.previous_action.fill(0)
    assert b.snapshot()==before
    return dict(perturbations=where, identical_public_history_steps=len(changes)*7,
                identical_actor_decisions=len(changes)*7*len(NAMES), visible_positive_controls=2)


# Scalar oracle with sets and tuples. It shares neither the movement nor the observation implementation.
def scalar_step(pos, food, walls, pulse, joint, size):
    next_pos = []
    for (y,x), a in zip(pos, joint, strict=True):
        dy, dx = ((-1,0),(0,1),(1,0),(0,-1))[a]
        goal = (y+dy, x+dx)
        allowed = 0 <= goal[0] < size and 0 <= goal[1] < size and goal not in walls
        next_pos.append(goal if allowed else (y,x))
    collision = next_pos[0] == next_pos[1]
    swap = tuple(next_pos[::-1]) == pos
    conflict = collision and next_pos[0] in food
    landing = pos if collision or swap else tuple(next_pos)
    eats = tuple(int(cell in food) for cell in landing)
    return landing, (food-set(landing)) | pulse, eats, (collision, swap, conflict)


def miniature():
    walls = np.zeros((1,3,3),bool)
    pulses = np.zeros((4,1,3,3),bool)
    pulses[0,0,0,[0,2]] = True
    # One pulse demonstrates collection followed by exogenous replenishment.
    pulses[2,0,0,2] = True
    layout = Layout(walls,np.array([[[1,0],[1,2]]],dtype=np.int16),pulses)
    tapes = np.array(list(product(range(16), repeat=3)), dtype=np.int8)
    def points(mask):
        return set(map(tuple,np.argwhere(mask).tolist()))
    oracle = []
    events = Counter()
    for choices in tapes:
        pos = ((1,0),(1,2)); food = points(pulses[0,0]); score = np.zeros(2,int)
        frames = []
        for tick,value in enumerate(choices,1):
            joint = (int(value)%4, int(value)//4)
            pos, food, eaten, event = scalar_step(pos,food,set(),points(pulses[tick,0]),joint,3)
            score += eaten
            board = np.zeros((3,3),bool)
            for y,x in food:board[y,x]=True
            frames.append((pos, board, tuple(score), eaten, event))
            for name,flag in zip(("collision","swap","contest"), event, strict=True): events[name] += int(flag)
        oracle.append(frames)
    m = Arena(layout.take(np.zeros(len(tapes),int)))
    for t in range(3):
        check_rows = [frames[t] for frames in oracle]
        code = tapes[:,t]
        step = m.step(np.stack((code%4,code//4),axis=1))
        fields = (m.pos,m.food,m.scores,step.collected,np.stack((step.collision,step.swap,step.contested_food),axis=1))
        for j, actual in enumerate(fields):
            np.testing.assert_array_equal(actual,np.asarray([r[j] for r in check_rows]))
        np.testing.assert_array_equal(step.reward,step.collected-step.collected[:,::-1])
    assert all(v>0 for v in events.values()) and m.done
    # Same fixed second player's actions. Change just the first action of the first player.
    pair = None
    lookup = {tuple(t):i for i,t in enumerate(tapes.tolist())}
    for i,t in enumerate(tapes.tolist()):
        for act in range(4):
            foil = (t[0]//4*4+act,t[1],t[2])
            j = lookup[foil]
            margin = m.scores[[i,j],0]-m.scores[[i,j],1]
            if margin[0]>0 and margin[1]<0:
                pair = dict(tapes=[t,list(foil)],scores=m.scores[[i,j]].tolist())
                break
        if pair:break
    assert pair is not None
    return dict(action_sequences=len(tapes), transitions=int(tapes.size), events=dict(events),
                first_action_changes_winner=pair)


def technical():
    path = OUT/"tecnica.json"; end = OUT/"tecnica_sello.json"
    if end.exists():
        check(end);return
    checks = dict(batch_restart=batch_and_restart(), mirrored_transitions=mirror_trials(),
                  partial_observation=visibility_trials(), miniature=miniature())
    tests = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            str(ROOT/"test70.py")], capture_output=True, text=True)
    if tests.returncode:
        raise RuntimeError(tests.stdout + tests.stderr)
    save_json(path, dict(**checks, pytest=tests.stdout.strip().splitlines()[-1]))
    seal(end, [path, *(ROOT/s for s in ("arena70.py","matches70.py","policies70.py","storage70.py","test70.py","audit70.py"))])
    print("Pruebas técnicas y minijuego verificados.", flush=True)


def decode_batch(job):
    """Replay all action tapes with linear cell IDs, precomputed neighbors and distance tables."""
    panel, version, start = job
    dest = block_path(panel, version, start)
    rec = load_json(dest.with_suffix(".json"))
    with np.load(dest, allow_pickle=False) as f:
        seeds = f["seeds"].tolist()
        assert seeds == seeds_for(panel)[start:start+rec["n"]]
        layout = Layout.seeded(seeds); n, side, _ = layout.walls.shape
        np.testing.assert_array_equal(f["layout_hashes"],layout_hashes(layout))
        codes = f["actions"]
        seats = f["seat_stats"]; games = f["game_stats"]
    k, _, legs, horizon = codes.shape
    assert (k,legs,horizon)==(len(PAIRS),2,len(layout.pulses)-1) and (codes<16).all()
    replay = codes.transpose(1,0,2,3).reshape(-1,horizon)
    world = np.repeat(np.arange(n),k*2)
    rows = np.arange(len(world)); index = rows[:,None]
    u = np.arange(side**2)
    ys, xs = u//side, u%side
    adjacency = np.empty((n,len(u),4),int)
    for a,(dy,dx) in enumerate(((-1,0),(0,1),(1,0),(0,-1))):
        y,x=ys+dy,xs+dx
        candidate=y.clip(0,side-1)*side+x.clip(0,side-1)
        legal=(x>=0)&(y>=0)&(x<side)&(y<side)&~layout.walls.reshape(n,-1)[:,candidate]
        adjacency[:,:,a]=np.where(legal,candidate,u)
    flat = layout.starts[...,0]*side+layout.starts[...,1]
    pos = flat[world]; eaten=np.zeros((len(world),2),dtype=int)
    stock=layout.pulses[0].reshape(n,-1)[world]
    visited=np.zeros((len(world),2,side**2),bool)
    visited[index,[0,1],pos]=True
    manhattan = (abs(ys[:,None]-ys)+abs(xs[:,None]-xs)).astype(np.int8)
    visible = (abs(ys[:,None]-ys)<=RADIUS)&(abs(xs[:,None]-xs)<=RADIUS)
    seat_ledger=np.zeros((len(world),2,len(SEAT_FIELDS)),int)
    game_ledger=np.zeros((len(world),len(GAME_FIELDS)),int)
    for t, byte in enumerate(replay.T,1):
        desired=adjacency[world[:,None],pos,np.column_stack((byte%4,byte//4))]
        collision=desired[:,0]==desired[:,1]
        swap=(desired[:,0]==pos[:,1]) & (desired[:,1]==pos[:,0])
        contended=collision & stock[rows,desired[:,0]]
        sight=stock & visible[pos[:,0]] & visible[pos[:,1]]
        both=sight.any(1)
        new=np.where((collision|swap)[:,None],pos,desired)
        food=stock[index,new]
        for seat in (0,1):
            d0=np.where(sight,manhattan[pos[:,seat]],127).min(1)
            d1=np.where(sight,manhattan[new[:,seat]],127).min(1)
            seat_ledger[:,seat,6]+=(d1<d0)
        stock[index,new]=False
        stock |= layout.pulses[t].reshape(n,-1)[world]
        visited[index,[0,1],new]=True
        eaten+=food
        north, south = new//side<side//2,new//side>side//2
        seat_ledger[...,2]+=north;seat_ledger[...,3]+=south
        seat_ledger[...,4]+=north & food;seat_ledger[...,5]+=south & food
        game_ledger+=np.column_stack((collision,swap,contended,both,food[:,0]!=food[:,1]))
        pos=new
    seat_ledger[...,0]=eaten;seat_ledger[...,1]=visited.sum(-1)
    expected=seats.transpose(1,0,2,3,4).reshape(seat_ledger.shape)
    np.testing.assert_array_equal(seat_ledger,expected)
    np.testing.assert_array_equal(game_ledger,games.transpose(1,0,2,3).reshape(game_ledger.shape))
    # Independently request actual public player decisions for a map from every shard and every seat.
    sample=key("resimulation",panel,start)%n
    tiny=layout.take([sample])
    for j,(a,b) in enumerate(PAIRS):
        for leg, pair in enumerate(((a,b),(b,a))):
            h,s,g=play(tiny,[seeds[sample]],tuple(NAMES[z] for z in pair),leg)
            np.testing.assert_array_equal(h[0],codes[j,sample,leg])
            np.testing.assert_array_equal(s[0],seats[j,sample,leg])
            np.testing.assert_array_equal(g[0],games[j,sample,leg])
    # Wins are kept in integer half-point units as an independent check on the statistical orientation.
    score=eaten.reshape(n,k,legs,2)
    credits=np.sign(score[:,:,:,0]-score[:,:,:,1])+1
    return dict(episodes=len(world),transitions=len(world)*horizon,resimulated=k*legs,seed_hashes=layout_hashes(layout).tolist(),
                first_credits=(credits[:,:,0]+2-credits[:,:,1]).sum(axis=0).tolist(),
                zero_food=int((eaten.sum(1)==0).sum()),drawn=int((eaten[:,0]==eaten[:,1]).sum()))


def audit(workers):
    version=sim_version();end=OUT/"auditoria_sello.json"
    if end.exists():
        check(end);return
    parents=[OUT/"tecnica_sello.json",OUT/"registro_sello.json"]
    jobs=[]
    for p in SIZES:
        folder=blocks(p,version)[0].parent
        parents.extend((folder/"sello.json",folder/"resultados_sello.json"))
        jobs.extend((p,version,int(f.stem)) for f in blocks(p,version))
    for f in parents:check(f)
    clock=perf_counter()
    reports=parallel(decode_batch,jobs,workers)
    total=Counter();seen_maps=set()
    rpanels={}
    for p in SIZES:
        selected=[r for job,r in zip(jobs,reports,strict=True) if job[0]==p]
        counts={name:sum(r[name] for r in selected) for name in ("episodes","transitions","resimulated","zero_food","drawn")}
        hashes=[v for r in selected for v in r["seed_hashes"]]
        assert len(hashes)==len(set(hashes))==SIZES[p] and not seen_maps.intersection(hashes)
        seen_maps.update(hashes)
        public=load_json(blocks(p,version)[0].parent/"resultados.json")
        credits=np.sum([r["first_credits"] for r in selected],axis=0)/(4*SIZES[p])
        for j,(a,b) in enumerate(PAIRS):
            cell=NAMES[a]+"|"+NAMES[b]
            stats=public["cells"][cell]
            assert np.isclose((stats["wins"]+.5*stats["ties"])/stats["perspectives"],
                              public["estimates"]["score:"+cell]["mean"])
            if a!=b:
                assert np.isclose(credits[j],public["estimates"]["score:"+cell]["mean"])
        assert np.isclose(counts["zero_food"]/counts["episodes"],public["zero_food"])
        assert np.isclose(counts["drawn"]/counts["episodes"],public["draws"])
        assert counts["episodes"]==public["episodes"]
        rpanels[p]=counts;total.update(counts)
    from context70 import analyze_context
    analyze_context(version)
    parents.append(OUT/"contexto_sello.json")
    dest=OUT/"auditoria.json"
    save_json(dest,dict(panels=rpanels,total=dict(total),unique_map_schedules=len(seen_maps),wall_s=perf_counter()-clock,
                       workers=workers,technical=load_json(OUT/"tecnica.json")["batch_restart"]["fresh_process_sha256"]))
    seal(end,[dest,*parents])
    print("Auditoría independiente:",total["episodes"],"partidas reconstruidas.",flush=True)


def verify():
    v=sim_version()
    for p in SIZES:
        home=blocks(p,v)[0].parent
        check(home/"sello.json");check(home/"resultados_sello.json")
    for name in ("tecnica","registro","contexto_previo","contexto","auditoria","entrega"):
        check(OUT/(name+"_sello.json"))
    print("Motores, particiones, partidas, resultados y entrega íntegros.",flush=True)


if __name__=="__main__" and sys.argv[1:]==["fingerprint"]:
    print(fingerprint())
