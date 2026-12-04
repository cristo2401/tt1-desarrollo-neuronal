import argparse
from base71 import OUT, load_json, worker_lock


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("qualify", "bridge", "pilot", "freeze", "confirm", "report", "verify", "all"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if not 1 <= args.workers <= 32:
        p.error("workers entre 1 y 32")
    from bridge71 import bridge
    if args.stage == "bridge":
        with worker_lock(OUT/"puente.lock"):
            print(bridge(args.workers)["results"], flush=True)
        return
    if args.stage == "qualify":
        from qualification71 import qualify
        with worker_lock(OUT/"calificacion.lock"):
            print(qualify(args.workers)["gates"], flush=True)
        return
    from experiment71 import execute
    execute(args.stage, args.workers)


if __name__ == "__main__":
    main()
