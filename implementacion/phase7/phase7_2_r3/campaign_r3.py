"""Entry points for the preregistered trial and recovery from completed blocks."""
import argparse
from time import monotonic
from design_r3 import (N, GROUP, PANELS, ROOT, OUT, R2, CUTS, HORIZON, PAIRS, MASTERY, TOL,
                       load_json, parallel, seal, verify, save_json)
from league_r3 import run_group


def register():
    frozen = R2/"artifacts/integrado.json"
    policy = load_json(frozen)
    inputs = [ROOT/name for name in ("PROTOCOL.md","design_r3.py","cues_r3.py","league_r3.py","endpoints_r3.py","run.sh")]
    inputs.extend(R2/"artifacts"/name for name in policy["dependencies"])
    inputs.extend([frozen,R2/"artifacts/cierre.json",R2/"artifacts/integracion_sello.json"])
    inputs.extend(R2/name for name in ("player_r2.py","integration_r2.py","partial_r2.py","selector_r2.py","design_r2.py"))
    inputs.extend([R2.parent/"phase7_2_r1/development_r1.py",R2.parent/"phase7_2_r1/games_r1.py",
                   R2.parent/"phase7_1/learner71.py"])
    gx=ROOT.parents[1]/"phase5_GALAXY/galaxy_5"
    inputs.extend(gx/"galaxy_5_3"/name for name in ("anatomy53.py","risk53.py","life53.py"))
    inputs.append(gx/"galaxy_5_2_r8/organism.py")
    registro = OUT/"registro.json"
    spec = dict(panels={p:N for p in PANELS},pilot="piloto",horizon=HORIZON,paired_boards=PAIRS,
                cuts=list(CUTS),acquired=MASTERY,tolerance=TOL,confirmed=3,bootstrap=10000,
                unit="liga",groups=GROUP,primary_capacity=2,arms=["reusar","integrado"],confirmations=["principal","replica"])
    if not registro.exists():
        save_json(registro,spec,exclusive=True)
    if load_json(registro) != spec:
        raise ValueError("registro incompatible")
    seal(OUT/"registro_sello.json",[*inputs,registro])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("piloto","registro","entrenar","analizar","informe","verificar","todo"))
    parser.add_argument("--workers",type=int,default=16)
    args=parser.parse_args()
    if args.command=="piloto":
        start=monotonic()
        print(run_group(("piloto",0)),f"{monotonic()-start:.2f} s",flush=True)
        return
    if args.command in ("registro","todo"):
        register()
    verify(OUT/"registro_sello.json")
    if args.command in ("entrenar","todo"):
        start=monotonic()
        jobs=[(p,i) for i in range(0,N,GROUP) for p in PANELS]
        parallel(run_group,jobs,args.workers)
        print(f"{len(jobs)} grupos completos en {monotonic()-start:.1f} segundos",flush=True)
    if args.command in ("analizar","todo"):
        from analysis_r3 import analyze
        analyze()
    if args.command in ("todo","informe"):
        from report_r3 import publish
        publish()
    if args.command in ("todo","verificar"):
        from audit_r3 import audit
        audit(args.workers)

if __name__=="__main__":
    main()
