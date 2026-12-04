"""Campaña por generaciones, jueces posteriores al sello y verificación reproducible."""
import argparse
import os
from base72 import worker_lock
from design82 import OUT, register, registry
from league82 import frozen, train_all
from judge82 import judge_all, cross_all
from stats82 import analyse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?",default="todo",choices=("registro","entrenar","juez","cruces","analisis","auditar","informe","verificar","todo"))
    parser.add_argument("--workers",type=int,default=min(16,os.cpu_count() or 1))
    a=parser.parse_args()
    if a.workers<1:
        parser.error("se requiere al menos un trabajador")
    with worker_lock(OUT/"campaña.lock"):
        stage=a.stage
        stamp=register() if stage in ("registro","todo") else registry()
        if stage in ("entrenar","todo"):
            train_all(stamp,a.workers)
        if stage in ("juez","cruces","analisis","todo"):
            cohort=frozen(stamp)
            if stage in ("juez","todo"):
                judge_all(cohort,a.workers)
            if stage in ("cruces","todo"):
                cross_all(cohort,a.workers)
            if stage in ("analisis","todo"):
                analyse(cohort)
        if stage in ("auditar","todo"):
            from audit82 import audit
            audit(stamp,a.workers)
        if stage in ("informe","todo"):
            from report82 import report
            report()
        if stage in ("verificar","todo"):
            from report82 import verify
            verify()


if __name__=="__main__":
    main()
