"""Durable campaign stages from encoder fit to blinded recovery trajectories."""
import time

from base61 import OUT, PANELS, ROOT, SIX, unit
from campaign_r8 import seal
from common53 import check
from engram61 import training_resources
from neurodev_galaxy2.durability import load_json, save_json
from recover61 import trajectories
from run60 import parallel


def pairs(n, calibration=False):
    lives = range(12,24) if calibration else range(n)
    return [(p,i) for i in lives for p in PANELS]


def prepare(calibration):
    sources = [ROOT/s for s in ("base61.py","cohort61.py","engram61.py","recover61.py","PROTOCOL.md","workflow61.py")]
    design = OUT / "encoding_design.json"
    seal(design, [*sources, SIX/"artifacts/public_seal.json", SIX/"artifacts/audit_seal.json"])
    fitted = OUT / "resources_seal.json"
    if not fitted.exists():
        check(SIX/"artifacts/public_seal.json")
        start = time.perf_counter()
        training_resources()
        save_json(OUT/"fit_cost.json", {"cpu_process_seconds_wall":time.perf_counter()-start,
                                        "lineages":24, "kmeans_restarts":12, "kmeans_centers":32})
        seal(fitted, [design, OUT/"resources.npz", OUT/"fit_cost.json"])
    check(fitted)
    if calibration:
        prefix, group = "cal_trajectories", "cal_trajectories"
        jobs = pairs(0,True)
        required = [fitted]
    else:
        check(OUT/"choice_seal.json")
        n = load_json(OUT/"choice.json")["n"]
        prefix, group = "trajectories", "trajectories"
        jobs = pairs(n)
        required = [fitted, OUT/"choice_seal.json", OUT/f"cohorts_{n}.json"]
        check(required[-1])
    end = OUT / f"{prefix}_seal.json"
    if not end.exists():
        parallel(trajectories, [(p,i,calibration) for p,i in jobs], 10)
        seal(end, [*required, *(unit(group,p,i,s) for p,i in jobs for s in (".npz",".json"))])
    check(end)
    print("Trayectorias selladas:", prefix, len(jobs), "vidas", flush=True)


if __name__ == "__main__":
    from neurodev_galaxy2.durability import worker_lock
    import sys
    with worker_lock(OUT/".campaign.lock"):
        prepare("--calibration" in sys.argv)
