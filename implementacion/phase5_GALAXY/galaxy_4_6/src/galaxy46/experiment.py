import copy
import torch
from galaxy2_r14.core import LinearAnchor
from galaxy35.training import fit,measure
from galaxy4r1.runtime import Carrier,restore,assert_neutral_episode
from galaxy4dna.experiment import context_features
from galaxy45.construction import physical_key
from neurodev_galaxy2.arena import Mechanism,MechanisticDataset,ArenaSplit
from neurodev_galaxy2.durability import load_json,worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART,settings,seed,digest,put,initialize_worker
from .construction import fresh_root,validate

def panels(q,outer=False,train_n=512):
    d={role:LinearAnchor(seed(q['id'],'A_data'),role,n,q['layout']) for role,n in
       [('a_train',2048),('a_qual',1024)]+([('a_eval',1024)] if outer else [])}
    for role,split in [('b_train',ArenaSplit.SEARCH_TRAIN),('b_qual',ArenaSplit.SEARCH_INNER)]+([('b_eval',ArenaSplit.POSTFREEZE_ECOLOGY)] if outer else []):
        d[role]=MechanisticDataset(Mechanism(q['mechanism']),split,seed=seed(q['id'],'B_data'),examples=train_n if role=='b_train' else 1024)
    return d

def parent_job(q):
    initialize_worker('cpu');directory=ART/'parents'/q['id'];out=directory/'result.json'
    if out.exists():return load_json(out)
    with worker_lock(directory/'.lock'):
        p,source=fresh_root(q,'P'),fresh_root(q,'Q')
        m=Carrier(seed(q['id'],'host'),layout=q['layout']).install('P',p,seed=seed(q['id'],'P'))
        d=panels(q);tr=fit(m,d['a_train'],d['a_qual'],updates=256,seed=seed(q['id'],'A_schedule'),directory=directory,cfg=settings())
        qual=measure(m,d['a_qual'],torch.device('cpu'))
        r={'query':q,'P':p,'source':source,'parent_hash':module_sha256(m),'qualified':qual['accuracy']>=.85,
           'qualification':qual,'seconds':tr['seconds'],'panels':{k:v.manifest() for k,v in d.items()}}
        if r['qualified']:r['context']=context_features(m,d,q,p,source)
        return put(out,r)

def path_for(q,a,phase,total,count=None):
    identity={'query':q,'action':physical_key(a),'phase':phase,'total':total,'static_count':count}
    return ART/'arms'/q['id']/digest(identity),identity

def install(parent,a,q,count=None):
    m=copy.deepcopy(parent);m.q_site=a['site']
    if a['program'] is not None:
        m.install('Q',a['program'] if count is None else None,seed=seed(q['id'],'Q',a['program']['program_sha256']),static_count=count)
    return m

def arm_job(payload):
    q,a,phase,total,count=payload;initialize_worker('cpu')
    if phase not in ('probe','final') or total not in (256,512):raise ValueError('horizon')
    p=load_json(ART/'parents'/q['id']/'result.json');validate(p,a)
    if not p['qualified']:raise ValueError('unqualified parent')
    directory,identity=path_for(*payload);out=directory/'result.json'
    if out.exists():
        r=load_json(out)
        if r['identity']!=identity:raise ValueError('cache identity')
        return r
    with worker_lock(directory/'.lock'):
        parent,_=restore(ART/'parents'/q['id']/'checkpoint.json');before=module_sha256(parent)
        m=install(parent,a,q,count);d=panels(q)
        r={'identity':identity,'action':a,'failure':None,'parent_hash':before,
           'resident_parameters':sum(x.numel() for x in m.parameters())}
        try:
            x=d['b_train'].device_tensors(torch.device('cpu'))[0][:32]
            calls=(x.reshape(-1,2,8,48)[:,0],x.reshape(-1,2,8,48)[:,1]) if d['b_train'].mechanism.episodic else (x[:16],x[16:])
            r['neutrality']=assert_neutral_episode(parent,m,calls)
            hs=[64,128,256] if phase=='probe' else [total]
            tr=fit(m,d['b_train'],d['b_qual'],updates=total,seed=seed(q['id'],'B_schedule',phase),
                directory=directory,cfg=settings(),horizons=hs,outer_panels={'A_inner':d['a_qual']})
            r.update(seconds=tr['seconds'],updates=total,examples=tr['examples'],horizons=tr['horizons'],model_hash=module_sha256(m),writes=tr['writes'])
            if phase=='probe':
                # Functional intervention is paired, read-only, and uses only inner labels.
                natural=[measure(m,d[k],torch.device('cpu')) for k in ('b_qual','a_qual')]
                gate=m.gates['Q'].detach().clone()
                with torch.no_grad():m.gates['Q'].zero_()
                closed=[measure(m,d[k],torch.device('cpu')) for k in ('b_qual','a_qual')]
                with torch.no_grad():m.gates['Q'].copy_(gate)
                r['functional']=[u[k]-v[k] for u,v in zip(natural,closed) for k in ('accuracy','loss')]
                if module_sha256(m)!=r['model_hash']:raise AssertionError('gate intervention mutated model')
        except FloatingPointError as e:
            r.update(failure=str(e),seconds=0.,updates=0,horizons={},functional=[0.]*4)
        if module_sha256(parent)!=before:raise AssertionError('parent mutated')
        return put(out,r)

def result(q,a,phase,total,count=None):return load_json(path_for(q,a,phase,total,count)[0]/'result.json')
