import os, time, concurrent.futures as cf
import multiprocessing as mp
from pathlib import Path
from neurodev_galaxy2.durability import worker_lock, load_json
from .common import ART, ROOT, settings, design, POLICIES, put
from .experiment import parent_job, policy_job, collection_job
from .learning import fit_models, calibrate
from .factory import pool


def bank_job(payload):
    q, t = payload
    from .common import initialize_worker

    initialize_worker("cpu")
    b = pool(q, t)
    return dict(query=q["id"], task=t, size=len(b["bank"]))


def run_batch(fn, items, workers, deadline):
    # Bounded submissions: no new job after deadline; active segments checkpoint independently.
    # Meta-model fitting initializes autograd in this parent. Forking it is unsafe.
    with cf.ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as ex:
        queue = iter(items)
        pending = {}
        for _ in range(workers):
            x = next(queue, None)
            if x is not None:
                pending[ex.submit(fn, x)] = x
        completed = 0
        last_resource_check = 0.0
        while pending:
            done, _ = cf.wait(pending, timeout=30, return_when=cf.FIRST_COMPLETED)
            if time.time() - last_resource_check >= 30:
                last_resource_check = time.time()
                size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                if size > settings()["max_gib"] * 2**30:
                    put(
                        ART / "STOP_RESOURCE.json",
                        dict(reason="disk budget", bytes=size),
                    )
                    raise RuntimeError("artifact storage budget reached")
            for f in done:
                item = pending.pop(f)
                f.result()
                completed += 1
                print(f"{fn.__name__} {completed}/{len(items)} {item}", flush=True)
                if time.time() < deadline:
                    x = next(queue, None)
                    if x is not None:
                        pending[ex.submit(fn, x)] = x
            if time.time() >= deadline and not pending:
                raise RuntimeError("session deadline; resume saved work")


def main():
    if os.getenv("GALAXY51_ISOLATED") != "1":
        raise RuntimeError("scientific worker must be isolated")
    began = time.time()
    cfg = settings()
    deadline = began + cfg["max_seconds"]
    os.environ["GALAXY51_DEADLINE"] = str(deadline)
    with worker_lock(ART / "worker.lock"):
        if (ART / "complete.json").exists():
            return
        qs = design("TRAIN") + design("CAL") + design("EVAL")
        run_batch(parent_job, qs, cfg["workers"], deadline)
        good = [
            q
            for q in qs
            if load_json(ART / "parents" / q["id"] / "result.json")["qualified"]
        ]
        run_batch(
            bank_job,
            [(q, t) for q in good for t in ("B", "C")],
            cfg["workers"],
            deadline,
        )
        run_batch(
            collection_job,
            [q for q in good if q["split"] in ("TRAIN", "CAL")],
            cfg["workers"],
            deadline,
        )
        fit_models()
        calibrate()
        good = [q for q in good if q["split"] == "EVAL"]
        run_batch(
            policy_job,
            [(q, p) for q in good for p in POLICIES],
            cfg["workers"],
            deadline,
        )
        put(
            ART / "complete.json",
            dict(
                contexts=len(good),
                runs=len(good) * len(POLICIES),
                seconds=time.time() - began,
                completed_unix=time.time(),
                outer_used=False,
            ),
        )


if __name__ == "__main__":
    main()
