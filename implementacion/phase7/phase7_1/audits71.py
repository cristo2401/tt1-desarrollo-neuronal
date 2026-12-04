"""Exact low-dimensional checks and a separate process to profile the real CPU/CUDA loop."""
from pathlib import Path
from time import perf_counter
import platform
import subprocess
import sys
import numpy as np
from base71 import ROOT, OUT, digest, save_json, load_json
from arena70 import Arena, Layout
from learner71 import Life, FourScores, distribution, signal, COMPASS
from game71 import play
from world71 import HORIZON


def gradients():
    walls = np.zeros((1,3,3),bool)
    schedule = np.zeros((2,1,3,3),bool)
    schedule[0,0,0,1] = True
    world = Layout(walls,np.array([[[1,1],[2,2]]]),schedule)
    pay = np.array([Arena(world).step(np.array([[a,1]])).reward[0,0] for a in range(4)])
    assert pay.tolist() == [1,0,0,0]
    z = np.array([.17,-.23])
    prob = distribution(z, COMPASS)
    grad = np.sum((prob*pay)[:,None]*(COMPASS-prob@COMPASS),axis=0)
    def objective(v):
        return float(distribution(v, COMPASS)@pay)
    eps = 1e-6
    eye = np.eye(2)*eps
    finite = np.array([(objective(z+e)-objective(z-e))/(2*eps) for e in eye])
    for a in range(4):
        _,slope = signal(dict(p=prob[None],action=np.array([a]),reward=np.array([pay[a]])),np.zeros(1),COMPASS)
        assert np.allclose(slope[0], pay[a]*(COMPASS[a]-prob@COMPASS))
    assert np.max(np.abs(finite-grad))<1e-8 and objective(z+.1*grad)>objective(z)
    # The full 40-step score surrogate also differentiates correctly with a causal, fixed baseline.
    actor = Life("dinamico",1,"derivada", "brujula")
    trace = play(actor,"patrulla_N","tecnica",0,"grad",1,episode=0)
    returns, slope = signal(trace,actor.base,actor.code)
    x, action = trace["x"],trace["action"]
    actual = x.T@slope/len(x)
    def surrogate(w):
        p = distribution(x@w+x[:,1,None],actor.code)
        return float((np.log(p[np.arange(len(x)),action])*returns).mean())
    perturb = np.eye(16).reshape(16,8,2)*eps
    numeric = np.array([(surrogate(e)-surrogate(-e))/(2*eps) for e in perturb]).reshape(8,2)
    err = abs(actual-numeric).max()
    assert err < 1e-7
    return dict(minigame_rewards=pay.tolist(), max_error_minigame=float(max(abs(finite-grad))),
                probability_before=objective(z), probability_after=objective(z+.1*grad),
                max_error_40_steps=float(err))


def continuations():
    actor = Life("dinamico",2,"prueba","brujula")
    for i in range(4):
        actor.update(play(actor,"patrulla_S","tecnica",0,"training",1,episode=i))
    snap = actor.snapshot()
    twin = Life.restore(snap)
    before = digest(snap)
    trace = play(actor,"ronda_N","tecnica",0,"training",1,episode=4)
    trace2 = play(twin,"ronda_N","tecnica",0,"training",1,episode=4)
    assert digest(twin.snapshot())==before
    for k in trace:
        assert np.array_equal(trace[k],trace2[k])
    actor.update(trace)
    twin.update(trace2)
    assert digest(actor.snapshot()) == digest(twin.snapshot())
    return dict(equal_fields=list(trace), identical_next_update=digest(twin.snapshot()), frozen=before)


def gpu_profile():
    import torch
    if not torch.cuda.is_available():
        return dict(available=False)
    a = Life("dinamico",2,"perfil","brujula")
    for head in a.body.heads:
        head.common[:] = np.arange(8)*.11
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    values = []
    for pairs in (1,16,32):
        timings = {}
        for dev in ("cpu","cuda"):
            def game():
                return play(a,"ronda_S","perfil",0,"mismo",pairs,device=dev)
            ref = game()
            samples=[]
            for _ in range(7):
                start=perf_counter()
                out=game()
                samples.append(perf_counter()-start)
                assert np.array_equal(out,ref)
            if dev=="cpu":
                cpu_ref=ref
            else:
                assert np.array_equal(cpu_ref,ref)
            timings[dev]=dict(seconds=float(np.median(samples)),steps_s=float(2*pairs*HORIZON/np.median(samples)))
        values.append(dict(pairs=pairs, **timings))
    return dict(available=True,device=torch.cuda.get_device_name(),float="float64",blases=1,
                max_alloc_mib=torch.cuda.max_memory_allocated()/2**20, benchmarks=values)


def technical():
    target = OUT/"tecnica.json"
    if target.exists():
        return
    from storage70 import check
    from base71 import ARENA
    check(ARENA/"artifacts/entrega_sello.json")
    grad=gradients()
    replica=continuations()
    subprocess.run([sys.executable,"-B",str(ROOT/"audits71.py"),"perfil"],check=True)
    save_json(target,dict(gradients=grad,continuation=replica,profile=load_json(OUT/"perfil.json"),
                          python=sys.version.split()[0],numpy=np.__version__,runtime=sys.executable,
                          host=platform.machine()))


if __name__ == "__main__":
    if sys.argv[1:] != ["perfil"]:
        raise SystemExit("indique perfil")
    save_json(OUT/"perfil.json",gpu_profile())
