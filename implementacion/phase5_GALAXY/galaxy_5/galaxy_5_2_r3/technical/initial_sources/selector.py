"""Sparse features, regularized contextual effects, and budgeted menu selection."""
from functools import lru_cache
import numpy as np
from design import ART, contexts, path_for, seed, put, load_json
from phenotype import get_parent

POLICIES=('BASE','RAW','DIRECT','SPARSE','RANDOM','SUPERVISED','CONTEXT')
LONG=('BASE','RAW','DIRECT','CONTEXT')

def squash_scale(x):
    return x.mean(0),np.maximum(x.std(0),.035)

def scale(x,stats):
    return np.clip((x-stats[0])/stats[1],-8,8)

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def omp(x,atoms):
    # Four-step orthogonal matching pursuit with independent supports.
    a=unit(atoms); z=np.zeros((len(x),len(a)))
    for i,v in enumerate(x):
        residual=v.copy();support=[]
        for _ in range(4):
            corr=np.abs(a@residual);corr[support]=-1
            j=int(corr.argmax())
            if corr[j]<1e-7:break
            support.append(j)
            weights=np.linalg.lstsq(a[support].T,v,rcond=1e-8)[0]
            residual=v-weights@a[support]
        if support:z[i,support]=weights
    return z

def dictionary(x,rand):
    a=unit(x[rand.choice(len(x),32,replace=False)].copy())
    errors=[]
    for _ in range(8):
        z=omp(x,a); residual=x-z@a
        for j in range(len(a)):
            active=np.flatnonzero(np.abs(z[:,j])>1e-9)
            if not len(active):continue
            err=residual[active]+z[active,j,None]*a[j]
            u,s,v=np.linalg.svd(err,full_matrices=False)
            a[j]=v[0];z[active,j]=u[:,0]*s[0]
            residual[active]=err-z[active,j,None]*a[j]
        errors.append(float(np.mean(residual**2)))
    return a,errors

def onehot(index,n):
    x=np.zeros(n);x[index]=1;return x

def inputs(q):
    bank=load_json(path_for('banks',q));assay=load_json(path_for('screen',q))
    entries=[a for t in bank['triples'] for a in t['arms']]
    x=np.asarray([a['signature'] for a in entries])
    response=np.asarray(assay['responses'])
    parent=get_parent(q)
    # Continuous bounded snapshot of the receiver's learned first body matrix.
    body=parent.body[0].weight.detach().numpy()
    context=np.r_[body.mean(1),body.std(1),q['rule'],q['polarity'],q['noise'],q['channel']/47]
    contextual=[]
    for i,a in enumerate(entries):
        t=bank['triples'][i//3]; k=3*(i//3)
        contextual.append(np.r_[context,onehot(i%3,3),t['fraction'],x[k],response[k],response[i],
                                 response[i]-response[k],(x[i]-x[k])*t['fraction']])
    y=np.asarray(assay['correct']).sum(1)/sum(assay['n'])
    return dict(q=q,x=x,c=np.asarray(contextual),y=y,
                delta=y-np.repeat(y[::3],3),live=np.array([a['live'] for a in entries]),
                keys=[a['row']['program_sha256'] for a in entries])

def representations(d,m):
    x=scale(d['x'],m['xs']);c=scale(d['c'],m['cs'])
    sparse=omp(x,m['atoms']);random=omp(x,m['random'])
    supervised=omp(x,m['supervised'][:,:x.shape[1]])
    return dict(DIRECT=x,SPARSE=sparse,RANDOM=random,SUPERVISED=supervised,
                CONTEXT=np.column_stack((x,c,sparse,supervised,c[:,-x.shape[1]:]*x)))

def fit_models(train,rep,family):
    x=np.concatenate([d['x'] for d in train]);c=np.concatenate([d['c'] for d in train])
    y=np.concatenate([d['y'] for d in train]);delta=np.concatenate([d['delta'] for d in train])
    rand=np.random.default_rng(seed(rep,family,'dict'))
    m=dict(xs=squash_scale(x),cs=squash_scale(c));xn=scale(x,m['xs'])
    m['atoms'],err=dictionary(xn,rand)
    m['supervised'],serr=dictionary(np.column_stack((xn,4*(y-.5),4*delta)),rand)
    m['random']=unit(rand.normal(size=m['atoms'].shape))
    m['errors']=[err,serr]
    feats=[representations(d,m) for d in train]
    m['heads']={}
    for method in feats[0]:
        arr=np.concatenate([v[method] for v in feats]);s=squash_scale(arr)
        z=scale(arr,s);spec=dict(s=s)
        if method=='DIRECT':
            spec.update(reference=z,y=y)
        else:
            # Cluster resampling by recipient preserves dependence within each triplet.
            blocks=np.arange(len(y)).reshape(len(train),-1)
            samples=[np.arange(len(y))]+[blocks[rand.integers(len(train),size=len(train))].ravel() for _ in range(5)]
            for reg in (1.,16.):
                fits=[]
                for ids in samples:
                    a=np.column_stack((z[ids],np.ones(len(ids))))
                    target=np.column_stack((y[ids]-.5,delta[ids]))
                    fits.append(np.linalg.solve(a.T@a+reg*np.eye(a.shape[1]),a.T@target))
                spec[str(reg)]=np.stack(fits)
        m['heads'][method]=spec
    return m

def scores(d,m,features,method,option):
    a=m['heads'][method];z=scale(features[method],a['s'])
    if method=='DIRECT':
        distance=((z[:,None]-a['reference'])**2).mean(-1)
        return a['y'][np.argsort(distance,axis=1,kind='stable')[:,:int(option[0])]].mean(1),0.
    z=np.column_stack((z,np.ones(len(z))))
    predictions=z@a[str(float(option[0]))]
    utility=.5+predictions[:,:,0]
    if method=='CONTEXT':
        utility=utility+.5*predictions[:,:,1]
    return utility[0],utility[1:].std(0)

def nominations(d,method,sc=None,unc=0.,threshold=None):
    q=d['q'];pool=np.arange(0 if method=='RAW' else 1,len(d['x']),3)
    rand=np.random.default_rng(seed(q['id'],'common_exploration'))
    permutation=rand.permutation(len(pool))
    explore=int(pool[permutation[0]])
    others=pool[permutation[1:]]
    base=sorted(others,key=lambda i:-int(d['live'][i]))[:2]
    fallback=False
    if sc is not None:
        top=sorted(others,key=lambda i:-sc[i])[:2]
        fallback=threshold is not None and float(np.max(np.broadcast_to(unc,sc.shape)[top]))>threshold
        if not fallback:base=top
    return [int(i) for i in base]+[explore],fallback

def winner(d,candidates):
    # NOOP is exactly .5 on each paired panel. Prefer it on a tie.
    best=sorted(candidates,key=lambda i:(-d['y'][i],d['keys'][i],i))[0]
    return int(best) if d['y'][best]>.5 else -1

def value(d,index):
    return float(d['y'][index]) if index>=0 else .5

def serialize(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,dict):return {k:serialize(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [serialize(v) for v in obj]
    return obj

def train_and_choose():
    for rep in range(3):
        for family in ('SET','GRID'):
            ids=lambda stage:[q for q in contexts(stage) if q['rep']==rep and q['layout']==family]
            train=[inputs(q) for q in ids('TRAIN')];cal=[inputs(q) for q in ids('CAL')]
            m=fit_models(train,rep,family);calfeat=[representations(d,m) for d in cal]
            opts={}
            for method in m['heads']:
                grid=[(k,None) for k in (3,9)] if method=='DIRECT' else [(reg,u) for reg in (1.,16.) for u in ((None,.06) if method=='CONTEXT' else (None,))]
                trials=[]
                for option in grid:
                    values=[]
                    for d,feat in zip(cal,calfeat):
                        pred,unc=scores(d,m,feat,method,option)
                        indices,_=nominations(d,method,pred,unc,option[1])
                        values.append(max(value(d,i) for i in indices[:2]))
                    trials.append(float(np.mean(values)))
                opts[method]=grid[int(np.argmax(trials))]
            put(ART/'models'/f'{rep}_{family}.json',serialize(dict(model=m,options=opts,
                    train=[d['q']['id'] for d in train],cal=[d['q']['id'] for d in cal])))
            for q in ids('EVAL'):
                d=inputs(q);feat=representations(d,m);policies={}
                for method in POLICIES:
                    args=() if method in ('BASE','RAW') else (*scores(d,m,feat,method,opts[method]),opts[method][1])
                    indices,fallback=nominations(d,method,*args)
                    policies[method]=dict(menu=indices,winner=winner(d,indices),fallback=fallback)
                put(path_for('decisions',q),dict(query=q,policies=policies,long={p:policies[p]['winner'] for p in LONG}))
