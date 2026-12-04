"""Warm, end-to-end comparison of the actual small actor on both sides with a CPU arena."""
from time import perf_counter
import numpy as np
from base72 import OUT,load_json,save_json
from arena72 import View,field,tickets,play
from world71 import view_seats
from policies70 import draws
from league72 import checkpoint


def timing():
    import torch
    from gpu71 import CudaActor
    models=checkpoint("piloto",0,"din_archivo",8)["views"]
    gpu=torch.cuda.is_available()
    results=[]
    for size in (1,16,96):
        batch=tickets("perfil",0,"perfil",size)
        def host():
            return play([models[0]]*len(batch),[models[1]]*len(batch),batch,tape=True)
        def device():
            arena=field(batch,"normal")
            co=[CudaActor(View(m),len(batch)) for m in models]
            keys=[np.array([v.actor if side==0 else v.rival for v in batch],dtype=np.uint64) for side in (0,1)]
            seats=np.array([v.seat for v in batch])
            rows=np.arange(len(seats))
            tape=[]
            for t in range(arena.horizon):
                obs=arena.observe()
                moves=[]
                for side in (0,1):
                    p=co[side].probabilities(view_seats(obs,seats if side==0 else 1-seats))
                    moves.append((draws(keys[side],t)[:,0,None]>=p.cumsum(1)[:,:-1]).sum(1))
                a,b=moves
                arena.step(np.column_stack((np.where(seats,b,a),np.where(seats,a,b))))
                tape.append(a+4*b)
            return arena.scores[rows,seats]-arena.scores[rows,1-seats],np.array(tape).T
        expected=host()
        row=dict(pairs=size)
        for name,fn in ([("cpu",host),("cuda",device)] if gpu else [("cpu",host)]):
            fn()
            samples=[]
            for _ in range(5):
                clock=perf_counter()
                actual=fn()
                samples.append(perf_counter()-clock)
                assert all(np.array_equal(x,y) for x,y in zip(expected,actual,strict=True))
            row[name]=float(2*size*40/np.median(samples))
        results.append(row)
    save_json(OUT/"perfil.json",dict(benchmarks=results,available=gpu,device=torch.cuda.get_device_name() if gpu else None,
                                  allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else 0))
if __name__=="__main__":
    timing()
