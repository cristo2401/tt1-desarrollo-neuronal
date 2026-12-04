"""Exploratory post-outcome mechanism audit; no retraining or new selection."""
import copy
from dataclasses import replace
from galaxy4r1.programs import Genome, row_for, verified
from neurodev_galaxy2.generation import Gene, GeneKind
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.durability import load_json
from galaxy52.common import ART,OUT,design,put,initialize_worker
from galaxy52.runtime import restore
from galaxy52.audit import outer
from galaxy52.training import measure

def vertical_write(row):
    p=verified(row).physical_program
    dep={};writes={}
    for n in p.nodes:
        d=set().union(*(dep[i] for i in n.inputs)) if n.inputs else set()
        if n.op.value=='INPUT':d.add('input')
        if n.op.value=='SHIFT' and n.attr('dy')!=0:d.add('vertical_shift')
        if n.op.value=='STATE_READ':d.add('state:'+n.attr('slot'))
        if n.op.value=='STATE_WRITE':writes[n.attr('slot')]=d.copy()
        dep[n.name]=d
    return any({'input','vertical_shift'} <= d and 'state:'+s in dep[p.output] for s,d in writes.items())

def main():
    initialize_worker('cpu')
    assert (OUT/'summary.json').exists()
    records=[]
    for q in design():
        if q['layout']!='GRID':continue
        b=load_json(ART/'pools'/f"{q['id']}.json")
        tagged={a['id']:vertical_write(a['program']) and a['behavior']['live'] for a in b['bank']}
        r=load_json(ART/'contexts'/f"{q['id']}.json")
        chosen=r['selected']['LONG'];a=next(a for a in b['menu'] if a['id']==chosen)
        m,_=restore(r['candidates'][chosen]['fit']['checkpoint'])
        before=measure(m,'B',outer(q,'B'),interventions=True)
        ablated=None
        if a['program'] is not None:
            g=Genome.from_dict(a['program']['builder'])
            if any(gene.kind==GeneKind.SHIFT_Y for gene in g.base.genes):
                newg=replace(g,base=replace(g.base,genes=tuple(Gene(GeneKind.IDENTITY) if gene.kind==GeneKind.SHIFT_Y else gene for gene in g.base.genes)))
                newrow=row_for(newg,lineage='EXPLORATORY_SHIFT_ABLATION',origin={'source':chosen})
                spec=m.specs['Q1'];old=m.slots['Q1']
                block=BatchedCheckInterpreter(verified(newrow),initialization_seed=spec['seed'])
                assert {n:tuple(v.shape) for n,v in block.state_dict().items()}=={n:tuple(v.shape) for n,v in old.state_dict().items()}
                block.load_state_dict(old.state_dict(),strict=True)
                m.slots['Q1']=block;m.specs['Q1']={**spec,'program':newrow}
                m.configure('isolate','B','Q1')
                ablated=measure(m,'B',outer(q,'B'),interventions=True)
        records.append(dict(context=q['id'],bank_live=b['live_count'],bank_vertical_live=sum(tagged.values()),
                            menu_vertical_live=sum(tagged.get(a['id'],False) for a in b['menu']),
                            selected_vertical_live=tagged.get(chosen,False),
                            before=before,without_vertical_shift=ablated,factory_failure=b.get('failure')))
    put(OUT/'mechanisms_exploratory.json',dict(records=records,post_outcome=True,no_retraining=True,
                                             scope='Read-only diagnostic; not a new validated factory'))
    print([(r['context'],r['bank_vertical_live'],r['menu_vertical_live'],r['before']['intact']['final_accuracy'],
            None if r['without_vertical_shift'] is None else r['without_vertical_shift']['intact']['final_accuracy']) for r in records])

if __name__=='__main__':main()
