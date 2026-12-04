"""Secondary, pilot-locked comparison of a perfectly informed restricted selector to fixed agents."""
import numpy as np
from arena70 import Layout
from matches70 import PAIRS
from policies70 import NAMES
from stats70 import estimates, read_ledgers
from storage70 import ROOT, OUT, blocks, check, load_json, save_json, seal, seeds_for


def matrix_vectors(panel, version):
    points = read_ledgers(panel, version)[0][..., 0]
    left = (np.sign(points[..., 0] - points[..., 1]) + 1) / 2
    score = (left[:,:,0] + 1 - left[:,:,1]) / 2
    board = {}
    for j,(a,b) in enumerate(PAIRS):
        if a==b:
            board[NAMES[a],NAMES[b]] = np.full(score.shape[1], .5)
        else:
            board[NAMES[a],NAMES[b]] = score[j]
            board[NAMES[b],NAMES[a]] = 1-score[j]
    return board


def fixed_against_patrols(board, name):
    return (board[name,"patrulla_N"]+board[name,"patrulla_S"])/2


def register(version):
    end = OUT/"contexto_previo_sello.json"
    if end.exists():
        check(end)
        return end
    assert not any(list((OUT/"partidas"/version/p).glob("*.npz")) for p in ("principal","replica"))
    board = matrix_vectors("desarrollo",version)
    ranks = {k:float(fixed_against_patrols(board,k).mean()) for k in NAMES}
    dest = OUT/"contexto_previo.json"
    save_json(dest,dict(development=ranks, fixed_cautious=max(("cauta_N","cauta_S"),key=ranks.get),
                        fixed_open=max(NAMES,key=ranks.get)))
    seal(end,[dest, ROOT/"CONTEXTO.md", ROOT/"context70.py", blocks("desarrollo", version)[0].parent/"resultados_sello.json"])
    return end


def contrast(panel, version):
    choice = load_json(OUT/"contexto_previo.json")
    board = matrix_vectors(panel,version)
    oracle = (board["cauta_S","patrulla_N"]+board["cauta_N","patrulla_S"])/2
    cautious = fixed_against_patrols(board,choice["fixed_cautious"])
    open_agent = fixed_against_patrols(board,choice["fixed_open"])
    e = estimates(dict(oracle=oracle, cautious=cautious, generalist=open_agent,
                       vs_cautious=oracle-cautious, vs_generalist=oracle-open_agent), panel)
    balance = []
    seeds = seeds_for(panel)
    for path in blocks(panel,version):
        start = int(path.stem)
        n = load_json(path.with_suffix(".json"))["n"]
        layout = Layout.seeded(seeds[start:start+n])
        r = layout.walls.shape[1]//2
        supply = layout.pulses.sum(axis=(0,3),dtype=int)
        balance.extend(np.sign(supply[:,:r].sum(1)-supply[:,r+1:].sum(1)).tolist())
    strata = {}
    for v,label in ((1,"norte"),(0,"igual"),(-1,"sur")):
        which=np.equal(balance,v)
        if not which.any():
            strata[label]=dict(n=0)
            continue
        diff = {s:(board["cauta_"+opp,"patrulla_"+s]-board["cauta_"+s,"patrulla_"+s])[which]
                for s,opp in (("N","S"),("S","N"))}
        strata[label]=dict(n=int(which.sum()), estimates=estimates(diff,panel+label))
    return dict(estimates=e,strata=strata)


def analyze_context(version):
    end=OUT/"contexto_sello.json"
    if end.exists():
        check(end);return
    dest=OUT/"contexto.json"
    save_json(dest,{p:contrast(p,version) for p in ("principal","replica")})
    seal(end,[dest,OUT/"contexto_previo_sello.json",OUT/"registro_sello.json",
              *(blocks(p,version)[0].parent/"resultados_sello.json" for p in ("principal","replica"))])
