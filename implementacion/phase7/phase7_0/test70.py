"""Instrument tests which must pass before the held-out maps can be opened."""
from collections import deque
import subprocess
import sys
import numpy as np
import pytest
from arena70 import Arena, Layout, EAST, WEST, NORTH, SOUTH, FOOD, WALL
from matches70 import Match
from policies70 import NAMES, Player
import storage70


def fixture(positions, horizon=2, size=5):
    return Layout(np.zeros((1,size,size),bool), np.array([positions],dtype=np.int16),
                  np.zeros((horizon+1,1,size,size),bool))


@pytest.mark.parametrize("bad", [[-1,0], [0,4], [True,False], [0.5,2]])
def test_joint_validation_precedes_any_write(bad):
    m=Arena(fixture([[2,1],[2,3]]))
    state=m.snapshot()
    with pytest.raises(ValueError):
        m.step([bad])
    assert m.snapshot()==state
    with pytest.raises(ValueError):
        m.step([0,1])
    assert m.snapshot()==state


@pytest.mark.parametrize("start,actions,landing,event", [
    ([[2,1],[2,3]], [EAST,WEST], [[2,1],[2,3]], "collision"),
    ([[2,1],[2,2]], [EAST,WEST], [[2,1],[2,2]], "swap"),
    ([[2,1],[2,2]], [EAST,EAST], [[2,2],[2,3]], "follow"),
    ([[2,1],[2,0]], [WEST,WEST], [[2,1],[2,0]], "collision"),
])
def test_simultaneous_resolution(start,actions,landing,event):
    m=Arena(fixture(start))
    moved=m.step([actions])
    np.testing.assert_array_equal(m.pos[0],landing)
    assert bool(moved.collision[0])==(event=="collision")
    assert bool(moved.swap[0])==(event=="swap")


def test_order_of_pickup_and_pulses_and_clock():
    layout=fixture([[2,1],[2,3]])
    layout.pulses[0,0,1,[1,3]]=True
    layout.pulses[1,0,1,1]=True
    layout.walls[0,0,1]=True
    m=Arena(layout)
    x=m.step([[NORTH,NORTH]])
    assert x.collected.tolist()==[[1,1]] and x.reward.tolist()==[[0,0]]
    assert m.food[0,1,1] and not m.food[0,1,3]
    y=m.step([[NORTH,EAST]])
    assert y.collected.tolist()==[[1,0]] and y.reward.tolist()==[[1,-1]]
    assert m.done and m.scores.tolist()==[[2,1]]
    assert m.observe()[0].step==2
    with pytest.raises(RuntimeError):
        m.step([[WEST,EAST]])


def test_midpoint_never_awards_a_conflicting_move():
    layout=fixture([[2,1],[2,3]])
    layout.pulses[0,0,2,2]=True
    m=Arena(layout);ev=m.step([[EAST,WEST]])
    assert ev.contested_food[0] and m.food[0,2,2] and not ev.collected.any()


def test_layouts_connected_and_symmetric_with_legal_spawns():
    l=Layout.seeded(range(64))
    np.testing.assert_array_equal(l.walls,l.walls[...,::-1])
    np.testing.assert_array_equal(l.pulses,l.pulses[...,::-1])
    for i,walls in enumerate(l.walls):
        first=tuple(l.starts[i,0]);queue=deque([first]);seen={first}
        while queue:
            y,x=queue.popleft()
            for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                cell=yy,xx
                if 0<=yy<len(walls) and 0<=xx<len(walls) and not walls[cell] and cell not in seen:
                    seen.add(cell);queue.append(cell)
        assert len(seen)==np.count_nonzero(~walls)
        pos=l.starts[i]
        assert not l.pulses[0,i,pos[:,0],pos[:,1]].any()
        assert l.pulses[0,i].any()
    assert Layout.unpack(l.pack()).pack()==l.pack()


def test_policies_use_only_their_observation_and_legal_neighbors():
    seeds=list(range(12));l=Layout.seeded(seeds)
    for name in NAMES:
        m=Match(l,(name,"azar"),seeds,0)
        for _ in range(m.arena.horizon):
            before=m.arena.observe()
            a=m.actions()
            for seat,view in enumerate(before):
                offsets=np.array([[-1,0],[0,1],[1,0],[0,-1]])[a[:,seat]]+2
                assert not (view.tiles[np.arange(len(seeds)),offsets[:,0],offsets[:,1]]&WALL).any()
            m.arena.step(a)


def test_players_get_separate_buffers_and_rng():
    l=Layout.seeded([55]);m=Match(l,("azar","azar"),[55],0)
    a,b=m.arena.observe()
    assert not np.shares_memory(a.tiles,b.tiles)
    assert not np.shares_memory(a.reward,m.arena.reward)
    assert m.players[0].keys[0]!=m.players[1].keys[0]
    assert {k for k in a.__dataclass_fields__}=={"tiles","step","horizon","previous_action","reward"}


def test_checkpoint_rejects_other_versions():
    m=Arena(Layout.seeded([1]))
    snap=m.snapshot()
    snap["version"]="unknown"
    with pytest.raises(ValueError):
        Arena.restore(snap)


def test_failed_write_keeps_previous_committed_batch(tmp_path,monkeypatch):
    f=tmp_path/"demo.npz"
    storage70.npz(f,x=np.array([5]))
    before=storage70.sha(f)
    def midway(stream,**kwargs):
        stream.write(b"interrupted")
        raise OSError("interrupted write")
    monkeypatch.setattr(np,"savez_compressed",midway)
    with pytest.raises(OSError):
        storage70.npz(f,x=np.array([12]))
    assert storage70.sha(f)==before and list(tmp_path.iterdir())==[f]


def test_duplicate_worker_is_excluded_then_can_resume(tmp_path):
    path=tmp_path/"pair.lock"
    cmd=[sys.executable,"-B","-c",
         "import sys; from pathlib import Path; from neurodev_galaxy2.durability import worker_lock; "
         "cm=worker_lock(Path(sys.argv[1])); cm.__enter__(); cm.__exit__(None,None,None)",str(path)]
    with storage70.worker_lock(path):
        peer=subprocess.run(cmd,capture_output=True,text=True)
        assert peer.returncode!=0 and "another worker owns" in peer.stderr
    assert subprocess.run(cmd,capture_output=True).returncode==0


def test_completed_batch_resumes_and_detects_changed_archive(tmp_path,monkeypatch):
    monkeypatch.setattr(storage70,"OUT",tmp_path)
    job=("desarrollo","test",0,[51,52])
    storage70.simulate(job)
    f=storage70.block_path(*job[:3])
    initial=f.stat().st_mtime_ns
    storage70.simulate(job)
    assert f.stat().st_mtime_ns==initial
    with f.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="modificado"):
        storage70.simulate(job)
