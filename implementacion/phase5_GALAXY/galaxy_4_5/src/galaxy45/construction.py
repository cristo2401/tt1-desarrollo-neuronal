"""Two edits with physical identity, and a reversible 48-coordinate gene encoding."""
import copy
import torch
from neurodev_galaxy2.generation import GeneKind, ProgramGenome
from neurodev_galaxy2.contracts import SearchStratum
from galaxy4r1.programs import root, row_for, check
from galaxy4dna.construction import enumerate_actions, reconstruct, program_features, action_features
from .common import ART, seed, digest, put
from neurodev_galaxy2.durability import load_json

OPS=tuple(GeneKind)


def fresh_root(q,role):
    rng=torch.Generator().manual_seed(seed(q['id'],role,'root'))
    for i in range(2000):
        try:
            g=root(rng,q['layout'],SearchStratum.CROSS_CALL_STATE,768,'G0')
            r=row_for(g,lineage=q['id'],origin={'role':role,'attempt':i});check(r,768)
            return r
        except (ValueError,TypeError):continue
    raise RuntimeError('root generation exhausted')


def full_features(row):
    """Injective within the declared layout/stratum; no attributes are discarded."""
    if row is None:return [0.]*48
    genes=row['genome']['genes']
    codes=[(OPS.index(GeneKind(g['kind']))+1)/len(OPS) for g in genes]
    values=[g['value']/48 for g in genes]
    return codes+[0.]*(16-len(genes))+values+[0.]*(16-len(genes))+[1.]*len(genes)+[0.]*(16-len(genes))


def decode_features(features,layout,stratum):
    if len(features)!=48:raise ValueError('encoding size')
    mask=features[32:];n=sum(round(x) for x in mask)
    if not 0<n<=16 or mask!=[1.]*n+[0.]*(16-n):raise ValueError('encoding mask')
    genes=[{'kind':OPS[round(features[i]*len(OPS))-1].value,'value':round(features[16+i]*48)} for i in range(n)]
    return ProgramGenome.from_dict({'layout':layout,'stratum':stratum,'genes':genes})


def physical_key(a):
    return digest({'program':None if a['program'] is None else a['program']['program_sha256'],
                   'site':a['site'],'plasticity':a['plasticity'],'action':a['action']})


def converted(a,parent,prefix=()):
    a=copy.deepcopy(a)
    a['edits']=[] if a['action']=='NOOP' else list(prefix)+([] if a['edit'] is None else [a['edit']])
    a['root_hash']=parent['source']['program_sha256']
    a['parent_hash']=parent['parent_hash']
    a['id']=physical_key(a)
    return a


def menu_for(parent,first=None):
    if first is None or first['action']=='NOOP':
        source=parent['source'];prefix=[]
    else:
        source=first['program'];prefix=first['edits']
    path=ART/'menus'/parent['query']['id']/(digest({'source':source['program_sha256'],'prefix':prefix})+'.json')
    if path.exists():return load_json(path)
    m=enumerate_actions(source)
    m['actions']=[converted(a,parent,prefix) for a in m['actions']]
    return put(path,m)


def validate(parent,a):
    if a['parent_hash']!=parent['parent_hash'] or a['root_hash']!=parent['source']['program_sha256']:
        raise ValueError('stale parent or root')
    if a['site'] not in ('PRE_BODY','POST_BODY') or a['plasticity'] not in ('ALL','Q_ONLY'):
        raise ValueError('unknown site or plasticity')
    if a['id']!=physical_key(a):raise ValueError('physical identity')
    if a['action']=='NOOP':
        if a['program'] is not None or a['edits'] or a['plasticity']!='ALL':raise ValueError('NOOP contract')
        return
    if a['action']!='ADD_Q' or len(a['edits'])>2:raise ValueError('edit budget')
    r=parent['source']
    for edit in a['edits']:r=reconstruct(r,edit)
    if r['program_sha256']!=a['program']['program_sha256'] or r['cost']!=a['program']['cost']:
        raise ValueError('edit trace does not construct program')
    check(a['program'])


def features(parent,first,candidate,response,kind):
    encoder=program_features if kind=='COMPACT' else full_features
    a=action_features(candidate)
    a[:48]=encoder(candidate['program'])
    current=parent['source'] if first['program'] is None else first['program']
    c=list(parent['context'][:22])+encoder(parent['P'])+encoder(current)
    if kind=='NO_RECEIVER':c[:70]=[0.]*70
    c+=([0.]*len(response) if kind=='BLIND' else response)
    return a+c


def admissible(actions,fixed=False):
    return [i for i,a in enumerate(actions) if not fixed or(a['site']=='PRE_BODY' and a['plasticity']=='ALL')]
