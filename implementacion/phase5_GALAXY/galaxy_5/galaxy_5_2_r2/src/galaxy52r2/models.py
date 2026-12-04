"""Train-only dictionaries; CAL only chooses fixed candidate hyperparameters."""
import time,warnings
import numpy as np
from sklearn.decomposition import MiniBatchDictionaryLearning,sparse_encode
from .common import ART,put,seed,settings,digest
from neurodev_galaxy2.durability import load_json
from .library import learn

def scaler(x):
    return dict(mean=x.mean(0).tolist(),scale=np.maximum(x.std(0),.05).tolist())

def standardized(x,s):
    return np.clip((np.asarray(x,dtype=np.float64)-np.asarray(s['mean']))/np.asarray(s['scale']),-10,10)

def codes(x,dictionary):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        z=sparse_encode(np.asarray(x),np.asarray(dictionary),algorithm='omp',
                        n_nonzero_coefs=settings()['sparsity'],n_jobs=1)
    if not np.isfinite(z).all():raise FloatingPointError('sparse code')
    return z,len(caught)

def ridge(x,y,alpha):
    mean=y.mean();b=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(y-mean))
    return dict(coef=b.tolist(),intercept=float(mean))

def knn(x,reference,y,k):
    distance=((x[:,None]-reference[None])**2).sum(-1)
    idx=np.argsort(distance,axis=1,kind='stable')[:,:min(k,len(reference))]
    # Fixed uniform neighborhood makes the same estimator act on both representations.
    return y[idx].mean(1)

def train(experience,banks):
    if any(r['query']['stage']!='TRAIN' for r in experience+banks):raise ValueError('meta train leak')
    began=time.perf_counter();result={}
    for layout in ('SET','GRID'):
        all_features={a['id']:a['features']['vector'] for b in banks if b['query']['layout']==layout for a in b['bank']}
        xx=np.asarray([all_features[h] for h in sorted(all_features)],dtype=np.float64)
        scale=scaler(xx);xx=standardized(xx,scale)
        dictionary=MiniBatchDictionaryLearning(n_components=settings()['atoms'],alpha=settings()['dictionary_alpha'],
            max_iter=settings()['dictionary_epochs'],batch_size=256,fit_algorithm='cd',n_jobs=1,
            transform_algorithm='omp',transform_n_nonzero_coefs=settings()['sparsity'],
            random_state=seed('dictionary',layout)%(2**32),tol=.001,max_no_improvement=20)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always');dictionary.fit(xx)
        atoms=dictionary.components_
        rows=[e for r in experience if r['query']['layout']==layout for e in r['examples'] if e['program'] is not None]
        x=standardized([e['features']['vector'] for e in rows],scale)
        y=np.asarray([e['utility'] for e in rows]);z,w=codes(x,atoms);cs=scaler(z);z=standardized(z,cs)
        all_z,aw=codes(xx,atoms)
        result[layout]=dict(scaler=scale,atoms=atoms.tolist(),code_scaler=cs,reference=x.tolist(),
            reference_codes=z.tolist(),targets=y.tolist(),reference_ids=[e['id'] for e in rows],
            ridges={str(a):ridge(x,y,a) for a in settings()['ridge_options']},
            dictionary_diagnostics=dict(training_programs=len(xx),labeled_examples=len(x),
                mean_active=float((np.abs(all_z)>1e-10).sum(1).mean()),
                max_active=int((np.abs(all_z)>1e-10).sum(1).max()),
                reconstruction_mse=float(((xx-all_z@atoms)**2).mean()),
                used_atoms=int(((np.abs(all_z)>1e-10).sum(0)>0).sum()),
                fit_warnings=[str(v.message) for v in cw],encode_warnings=w+aw,
                dictionary_iterations=int(dictionary.n_iter_)))
    lib=learn(experience)
    put(ART/'learned/library.json',lib)
    payload=dict(families=result,training_contexts=[r['query']['id'] for r in experience],
                 seconds=time.perf_counter()-began,library_version=lib['version'])
    return put(ART/'learned/precalibration.json',payload)

def predictions(model,layout,bank,method,option=None):
    if not bank:return []
    m=model['families'][layout]
    x=standardized([e['features']['vector'] for e in bank],m['scaler'])
    option=m['selected'][method] if option is None else option
    if method=='RIDGE':
        r=m['ridges'][str(float(option))];return (x@np.asarray(r['coef'])+r['intercept']).tolist()
    if method=='SPARSE':
        x,_=codes(x,m['atoms']);x=standardized(x,m['code_scaler']);ref=np.asarray(m['reference_codes'])
    elif method=='DIRECT':ref=np.asarray(m['reference'])
    else:raise ValueError('retriever')
    return knn(x,ref,np.asarray(m['targets']),int(option)).tolist()

def calibrate(model,contexts):
    if any(r['query']['stage']!='CAL' for r in contexts):raise ValueError('calibration leak')
    for layout in ('SET','GRID'):
        scores={};chosen={}
        rows=[r for r in contexts if r['query']['layout']==layout]
        for method in ('DIRECT','SPARSE','RIDGE'):
            options=settings()['ridge_options' if method=='RIDGE' else 'knn_options'];trial={}
            for option in options:
                errors=[]
                for r in rows:
                    entries=[a for a in r['examples'] if a['program'] is not None]
                    pred=predictions(model,layout,entries,method,option)
                    errors.append(float(np.mean((np.asarray(pred)-[a['utility'] for a in entries])**2)))
                trial[str(option)]=float(np.mean(errors))
            chosen[method]=min(options,key=lambda o:(trial[str(o)],o));scores[method]=trial
        model['families'][layout]['selected']=chosen
        model['families'][layout]['calibration_scores']=scores
    model['calibration_contexts']=[r['query']['id'] for r in contexts]
    model['version']=digest(model)
    return put(ART/'learned/final.json',model)
