"""Post-hoc descriptions. No model fitting, proposal generation or new selection."""
from collections import defaultdict
import numpy as np
import torch
from galaxy45.learning import ranks
from galaxy46.common import ART,OUT,put
from galaxy46.experiment import path_for
from neurodev_galaxy2.durability import load_json,load_checkpoint

analysis=load_json(OUT/'analysis.json');validation=load_json(OUT/'final_validation.json')
dec=load_json(ART/'decisions_evaluation.json')['rows'];predictions=defaultdict(list);resources=defaultdict(list)
for r in dec:
    p=load_json(ART/'parents'/r['context']/'result.json');q=p['query'];pool=load_json(ART/'pools'/(r['context']+'.json'))
    actions=[pool['NOOP']]+pool[r['factory']]
    def obs(a):return load_json(OUT/'measurements'/q['id']/(path_for(q,a,'final',512)[0].name+'.json'))
    n=obs(pool['NOOP'])['B'];target=np.array([obs(a)['B']-n for a in actions])
    if r['method'] in ('BLIND','SNAPSHOT','CURVE','FUNCTIONAL'):
        prediction=np.array(r['scores']);x,y=ranks(prediction),ranks(target)
        rho=0. if min(x.std(),y.std())==0 else float(np.corrcoef(x,y)[0,1])
        predictions[r['factory']+'/'+r['method']].append({'context':q['id'],
            'spearman':rho,'MAE_pp':100*float(np.abs(prediction-target).mean()),
            'MSE_pp2':10000*float(np.square(prediction-target).mean())})
    a=r['action'];cost={} if a['program'] is None else a['program']['cost']
    resources[r['factory']+'/'+r['method']].append({'Q_parameters':cost.get('resident_parameters',0),
        'Q_forward_MACs':cost.get('forward_macs_per_example',0),
        'has_inner_ops':bool(a['program'] and any(a['program']['builder']['edges'])),
        'NOOP':a['program'] is None})
bytask={}
for r in load_json(OUT/'diagnostics.json')['rows']:
    key=r['query']['mechanism']+'/'+r['kind']+'/'+str(r['train_n'])
    bytask.setdefault(key,[]).append(r)
diagnostics={k:{'B256_percent':100*float(np.mean([r['measurements']['256']['outer']['accuracy'] for r in rs])),
    'B1024_percent':100*float(np.mean([r['measurements']['1024']['outer']['accuracy'] for r in rs])),
    'train1024_percent':100*float(np.mean([r['measurements']['1024']['train']['accuracy'] for r in rs])),
    'parameters':float(np.mean([r['parameters'] for r in rs])),'blocks':len(rs)} for k,rs in bytask.items()}
models=[]
for path in (ART/'models').glob('*/*/checkpoint.json'):
    ck=load_checkpoint(path,device=torch.device('cpu'))
    models.append({'kind':ck['identity']['kind'],'seed':ck['identity']['seed'],'steps':ck['step'],
        'seconds':ck['seconds'],'train_RMSE_pp':10*float(np.sqrt(ck['training_mse']))})
macs=defaultdict(list)
for r in validation['MAC_proxy_rows']:macs[r['method']].append(r['forward_MAC_proxy'])
out={'status':'descriptive_posthoc_not_additional_confirmatory_tests',
    'prediction':{k:{'mean_within_block_spearman':float(np.mean([r['spearman'] for r in rs])),
                    'MAE_pp':float(np.mean([r['MAE_pp'] for r in rs])),
                    'RMSE_pp':float(np.sqrt(np.mean([r['MSE_pp2'] for r in rs])))} for k,rs in predictions.items()},
    'selected_resources':{k:{m:float(np.mean([v[m] for v in rs])) for m in rs[0]} for k,rs in resources.items()},
    'mean_logical_forward_MAC_proxy':{k:float(np.mean(v)) for k,v in macs.items()},
    'diagnostics':diagnostics,'model_fits':models}
put(OUT/'descriptive.json',out)
print('Descriptive analysis saved:',OUT/'descriptive.json')
