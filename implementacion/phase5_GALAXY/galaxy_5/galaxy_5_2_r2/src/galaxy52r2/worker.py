import concurrent.futures as cf
import multiprocessing as mp
import os,sys,time
from neurodev_galaxy2.durability import worker_lock,load_json
from .common import ART,design,settings,put
from .experiment import experience_job,evaluation_job
from .models import train,calibrate

def main(stage):
    if os.getenv('GALAXY52R2_ISOLATED')!='1':raise RuntimeError('isolated launcher required')
    ART.mkdir(parents=True,exist_ok=True)
    os.environ['GALAXY52R2_DEADLINE']=str(time.time()+settings()['max_seconds'])
    with worker_lock(ART/'.worker.lock'):
        began=time.perf_counter()
        if stage in ('TRAIN','CAL','EVAL'):
            if stage=='CAL':assert (ART/'complete_TRAIN.json').exists()
            if stage=='EVAL':assert (ART/'learned_seal.json').exists()
            with cf.ProcessPoolExecutor(max_workers=settings()['workers'],mp_context=mp.get_context('spawn')) as ex:
                job=evaluation_job if stage=='EVAL' else experience_job
                futures={ex.submit(job,q):q for q in design(stage)}
                for f in cf.as_completed(futures):
                    r=f.result()
                    print(dict(context=r['query']['id'],complete=True,
                               evaluated=len(r.get('examples',r.get('candidates',{})))),flush=True)
            put(ART/f'complete_{stage}.json',dict(stage=stage,contexts=len(design(stage)),complete=True))
        elif stage=='LEARN':
            experience=[load_json(ART/'experience'/f"{q['id']}.json") for q in design('TRAIN')]
            banks=[load_json(ART/'banks/TRAIN'/f"{q['id']}_RAW.json") for q in design('TRAIN')]
            train(experience,banks)
        elif stage=='CALIBRATE':
            experience=[load_json(ART/'experience'/f"{q['id']}.json") for q in design('CAL')]
            calibrate(load_json(ART/'learned/precalibration.json'),experience)
        else:raise ValueError('stage')
        print(dict(stage=stage,seconds=time.perf_counter()-began,complete=True),flush=True)

if __name__=='__main__':main(sys.argv[1])
