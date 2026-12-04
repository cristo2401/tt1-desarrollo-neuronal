"""Mamba campaign with separately sealed development, calibration and two held confirmations."""
import argparse
from time import monotonic
from design_r4 import (ROOT,OUT,R3,SIZES,CONFIGS,HELD,GROUP,ARMS,ROLL,blockfile,receipt,
                       load_json,save_json,sha,seal,verify,parallel)
from league_r4 import run_group
from policy_r4 import fit

def register():
    from design_r3 import verify as verify_r3
    verify_r3(R3/"artifacts/cierre.json")
    verify_r3(R3/"artifacts/registro_sello.json")
    docs=[ROOT/p for p in ("PROTOCOL.md","design_r4.py","access_r4.py","policy_r4.py","league_r4.py","metrics_r4.py","run.sh","campaign_r4.py")]
    parents=[R3/"artifacts/cierre.json",R3/"artifacts/registro_sello.json"]
    body=dict(sizes=SIZES,arms=list(ARMS),groups=GROUP,rollout=ROLL,configs={k:list(v) for k,v in CONFIGS.items()},
              independent_unit="liga",bootstrap=10000,noninferiority_pp=3)
    dest=OUT/"registro.json"
    if not dest.exists():
        save_json(dest,body,exclusive=True)
    if load_json(dest)!=body:
        raise ValueError("registro distinto")
    seal(OUT/"registro_sello.json",[*docs,*parents,dest])

def run_split(split,workers):
    start=monotonic()
    starts=list(range(0,SIZES[split],GROUP))
    parallel(run_group,[(split,i) for i in starts],workers)
    print(f"{split}: {SIZES[split]} ligas, {monotonic()-start:.1f} s",flush=True)
    seal(OUT/(split+"_sello.json"),[receipt(blockfile(split,i,b)) for i in starts for b in range(5)])

def develop(workers):
    run_split("desarrollo",workers)
    stamp=OUT/"modelo_sello.json"
    if not stamp.exists():
        fit()
        seal(stamp,[OUT/"desarrollo_sello.json",OUT/"selector.json.gz",OUT/"ajuste.json",OUT/"registro_sello.json"])
    verify(stamp)

def calibrate(workers):
    from metrics_r4 import calibrate_policy
    verify(OUT/"modelo_sello.json")
    run_split("calibracion",workers)
    stamp=OUT/"congelado_sello.json"
    if not stamp.exists():
        calibrate_policy()
        seal(stamp,[OUT/"modelo_sello.json",OUT/"selector.json.gz",OUT/"politica_congelada.json",OUT/"calibracion_sello.json"])
    verify(stamp)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("piloto","registro","desarrollo","calibracion","confirmar","analizar","informe","verificar","todo"))
    p.add_argument("--workers",type=int,default=16)
    args=p.parse_args();cmd=args.command
    if cmd=="piloto":
        run_split("piloto",1)
        return
    if cmd in ("registro","todo"):
        register()
    verify(OUT/"registro_sello.json")
    if cmd in ("desarrollo","todo"):
        develop(args.workers)
    if cmd in ("calibracion","todo"):
        calibrate(args.workers)
    if cmd in ("confirmar","todo"):
        verify(OUT/"congelado_sello.json")
        for split in HELD:
            run_split(split,args.workers)
    if cmd in ("analizar","todo"):
        from metrics_r4 import analyze
        analyze()
    if cmd in ("informe","todo"):
        from report_r4 import publish
        publish()
    if cmd in ("verificar","todo"):
        from audit_r4 import audit
        audit(args.workers)

if __name__=="__main__":
    main()
