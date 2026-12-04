import argparse
from base72 import OUT, parallel, seal, verify, worker_lock, unit, load_json
from league72 import fit
from judge72 import examine


def reference(workers):
    end=OUT/"referencias_sello.json"
    if end.exists():
        verify(end)
        return
    from risk53 import policy
    policy()
    parallel(fit,[("referencias",i) for i in range(2)],workers)
    seal(end,[unit("referencias",i)/"entrenamiento_sello.json" for i in range(2)])


def pilot(workers):
    reference(workers)
    from risk53 import policy
    policy()
    for n in (4,):
        parallel(fit,[("piloto",i) for i in range(n)],workers)
        parallel(examine,[("piloto",i,32) for i in range(n)],workers)
    seal(OUT/"piloto_sello.json",[unit("piloto",i)/"juicio_sello.json" for i in range(4)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pilot","freeze","train","judge","report","all","verify"))
    p.add_argument("--workers",type=int,default=16)
    opts=p.parse_args()
    if not 1<=opts.workers<=32:
        p.error("workers entre 1 y 32")
    with worker_lock(OUT/"campana.lock"):
        if opts.stage=="pilot":
            pilot(opts.workers)
            print("Cuatro pares piloto y dos ligas de referencia completos.",flush=True)
        else:
            from run72 import execute
            execute(opts.stage,opts.workers)


if __name__=="__main__":
    main()
