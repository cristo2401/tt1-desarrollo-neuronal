import concurrent.futures as cf
import multiprocessing as mp
import os, time
from neurodev_galaxy2.durability import worker_lock
from .common import ART, design, settings, put
from .experiment import context_job

def main():
    if os.getenv('GALAXY52_ISOLATED') != '1':
        raise RuntimeError('scientific run requires isolated launcher')
    ART.mkdir(parents=True, exist_ok=True)
    os.environ['GALAXY52_DEADLINE'] = str(time.time()+settings()['max_seconds'])
    with worker_lock(ART/'.worker.lock'):
        began = time.perf_counter()
        with cf.ProcessPoolExecutor(max_workers=settings()['workers'], mp_context=mp.get_context('spawn')) as ex:
            futures = {ex.submit(context_job, q): q for q in design()}
            for f in cf.as_completed(futures):
                r = f.result()
                acc = r['candidates'][r['selected']['LONG']]['long']
                print(dict(context=r['query']['id'], complete=True, inner_long_accuracy=acc), flush=True)
        put(ART/'complete.json', dict(contexts=len(design()), complete=True))
        print(dict(seconds=time.perf_counter()-began, completed=len(design())), flush=True)

if __name__ == '__main__':
    main()
