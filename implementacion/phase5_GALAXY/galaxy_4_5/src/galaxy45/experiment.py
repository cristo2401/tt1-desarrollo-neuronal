import copy
import time
import torch
from galaxy2_r14.core import LinearAnchor
from galaxy35.training import fit,measure
from galaxy4r1.runtime import Carrier,restore,assert_neutral_episode
from galaxy4dna.experiment import context_features
from neurodev_galaxy2.arena import Mechanism,MechanisticDataset,ArenaSplit
from neurodev_galaxy2.durability import load_json,load_checkpoint,worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART,seed,settings,put,digest,initialize_worker
from .construction import fresh_root,validate,physical_key


def panels(q,outer=False):
    cfg=settings()
    d={role:LinearAnchor(seed(q['id'],'A_data'),role,n,q['layout']) for role,n in
       [('a_train',2048),('a_qual',1024)]+([('a_eval',1024)] if outer else [])}
    for role,split in [('b_train',ArenaSplit.SEARCH_TRAIN),('b_qual',ArenaSplit.SEARCH_INNER)]+([('b_eval',ArenaSplit.POSTFREEZE_ECOLOGY)] if outer else []):
        d[role]=MechanisticDataset(Mechanism(q['mechanism']),split,seed=seed(q['id'],'B_data'),examples=512 if role=='b_train' else 1024)
    return d


def parent_job(q):
    initialize_worker('cpu');directory=ART/'parents'/q['id'];out=directory/'result.json'
    if out.exists():return load_json(out)
    with worker_lock(directory/'.lock'):
        p,source=fresh_root(q,'P'),fresh_root(q,'Q')
        m=Carrier(seed(q['id'],'host'),layout=q['layout']).install('P',p,seed=seed(q['id'],'P'))
        d=panels(q)
        tr=fit(m,d['a_train'],d['a_qual'],updates=256,seed=seed(q['id'],'A_schedule'),directory=directory,cfg=settings())
        qual=measure(m,d['a_qual'],torch.device('cpu'))
        r={'query':q,'P':p,'source':source,'parent_hash':module_sha256(m),'qualified':qual['accuracy']>=.85,
           'qualification':qual,'training_seconds':tr['seconds'],'panels':{k:v.manifest() for k,v in d.items()}}
        if r['qualified']:r['context']=context_features(m,d,q,p,source)
        return put(out,r)


def path_for(q,a,phase,updates,count=None):
    identity={'query':q,'physical_action':physical_key(a),'phase':phase,'updates':updates,'static_count':count}
    return ART/'arms'/q['id']/digest(identity),identity


def install(parent,a,q,count=None):
    m=copy.deepcopy(parent);m.q_site=a['site']
    if a['program'] is not None:
        m.install('Q',a['program'] if count is None else None,seed=seed(q['id'],'Q',a['program']['program_sha256']),static_count=count)
        if a['plasticity']=='Q_ONLY':
            for n,p in m.named_parameters():p.requires_grad_(n.startswith('slots.Q.') or n=='gates.Q')
    return m


def arm_job(payload):
    q,a,phase,total,count=payload
    initialize_worker('cpu')
    if phase not in ('probe','final') or total not in (64,128,256) or(phase=='final' and total!=256):raise ValueError('horizon contract')
    p=load_json(ART/'parents'/q['id']/'result.json');validate(p,a)
    if not p['qualified']:raise ValueError('unqualified parent')
    directory,identity=path_for(*payload);out=directory/'result.json'
    if out.exists():
        r=load_json(out)
        if r['identity']!=identity:raise ValueError('cache identity')
        return r
    with worker_lock(directory/'.lock'):
        parent,_=restore(ART/'parents'/q['id']/'checkpoint.json')
        before=module_sha256(parent);m=install(parent,a,q,count);d=panels(q)
        r={'identity':identity,'action':a,'failure':None,'parent_hash':before,
           'resident_parameters':sum(x.numel() for x in m.parameters()),'trainable_parameters':sum(x.numel() for x in m.parameters() if x.requires_grad)}
        try:
            x=d['b_train'].device_tensors(torch.device('cpu'))[0][:32]
            calls=(x.reshape(-1,2,8,48)[:,0],x.reshape(-1,2,8,48)[:,1]) if d['b_train'].mechanism.episodic else (x[:16],x[16:])
            r['neutrality']=assert_neutral_episode(parent,m,calls)
            horizons=[h for h in (64,128,256) if h<=total]
            tr=fit(m,d['b_train'],d['b_qual'],updates=total,seed=seed(q['id'],'B_schedule',phase),directory=directory,
                   cfg=settings(),horizons=horizons,outer_panels={'A_inner':d['a_qual']})
            # These are INNER panels despite the inherited generic argument name.
            r.update(seconds=tr['seconds'],updates=tr['updates'],examples=tr['examples'],horizons=tr['horizons'],
                     model_hash=module_sha256(m),writes=tr['writes'])
            if a['plasticity']=='Q_ONLY':
                for n,v in parent.state_dict().items():
                    if n.startswith(('head.','slots.P.')) or n=='gates.P':
                        if not torch.equal(v,m.state_dict()[n]):raise AssertionError('frozen receiver changed')
        except FloatingPointError as e:
            r.update(failure=str(e),seconds=0.,updates=0,horizons={})
        if module_sha256(parent)!=before:raise AssertionError('parent mutation')
        return put(out,r)


def result(q,a,phase,total,count=None):return load_json(path_for(q,a,phase,total,count)[0]/'result.json')


def metric(r,h,name='B'):
    if r['failure']:return 0.
    d=r['horizons'][str(h)]
    return d['inner']['accuracy'] if name=='B' else d['outer']['A_inner']['accuracy']


def response(first_result,noop_result,h,first):
    if first_result['failure']:return [0.]*11+[1.]
    if noop_result['failure']:raise RuntimeError('common NOOP numerical failure; stop panel')
    d=first_result['horizons'][str(h)];n=noop_result['horizons'][str(h)]
    b=d['inner'];a=d['outer']['A_inner']
    return [b['accuracy'],min(10.,b['loss'])/10,a['accuracy'],min(10.,a['loss'])/10,
        b['accuracy']-n['inner']['accuracy'],a['accuracy']-n['outer']['A_inner']['accuracy'],
        d['gates'].get('Q',0.),d['gates'].get('P',0.),float(first['site']=='POST_BODY'),
        float(first['plasticity']=='Q_ONLY'),h/256,0.]
