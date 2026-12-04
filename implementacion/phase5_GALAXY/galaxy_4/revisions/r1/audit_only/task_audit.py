import copy
from collections import Counter

import torch
from galaxy4r1.common import ART,put,seed,settings,initialize_worker
from galaxy4r1.programs import row_for,verified
from galaxy4r1.probes import descriptor,memory_probe
from galaxy4r1.runtime import Carrier
from galaxy2_r14.core import panels
from neurodev_galaxy2.arena import Mechanism,_target,_episodic_target
from neurodev_galaxy2.durability import derived_seed
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from .fixtures import witness,FAMILIES
from .certify import same


def run():
    initialize_worker('cuda');symmetry=[];descriptors=[];labels=[];memory=[]
    for layout in ('SET','SEQUENCE','GRID'):
        for family in FAMILIES:
            if (family=='local' and layout=='SET') or(family=='pairs' and layout=='SEQUENCE'):continue
            row=row_for(witness(family,layout),lineage='technical',origin='sealed')
            ms=[descriptor(row,s) for s in (44101,44102,44103,44104,44105)]
            descriptors.append({'layout':layout,'family':family,'five_initializations':ms,
                                'distinct_cells':len({tuple(m['cell']) for m in ms}),
                                'scale_half':descriptor(row,44101,.5),'scale_double':descriptor(row,44101,2.)})
            for i in range(16):
                m=BatchedCheckInterpreter(verified(row),initialization_seed=i)
                rng=torch.Generator().manual_seed(i+44100);x=torch.randn(2,8,48,generator=rng)
                a=m(x,{}).output
                if layout=='SET':
                    p=torch.randperm(8,generator=rng);same(a[:,p],m(x[:,p],{}).output,exact=False)
                if layout=='SEQUENCE':
                    y=x.clone();y[:,4:]+=5*torch.randn(2,4,48,generator=rng)
                    same(a[:,:4],m(y,{}).output[:,:4])
            symmetry.append({'layout':layout,'family':family,'cases':16,'passed':True,
                             'claim':'permutation equivariance' if layout=='SET' else 'within-call prefix causality' if layout=='SEQUENCE' else 'grid fixtures differential only; geometry tested separately'})
        for mechanism in settings()['pilot_mechanisms'][layout]:
            panel_seed=seed('technical','tasks',mechanism);d=panels(panel_seed,mechanism,settings())
            tr=torch.Generator().manual_seed(derived_seed(derived_seed(panel_seed,'anchor'),'teacher'))
            teacher=torch.randn(48,generator=tr);teacher/=teacher.norm()
            assert canonical_sha256(teacher.tolist())==d['a_eval'].identity['teacher_sha256']
            assert torch.equal((d['a_eval'].tokens.mean(1)@teacher>0).long(),d['a_eval'].targets)
            x,y,_=d['b_eval'].device_tensors(torch.device('cpu'))
            anchor_labels=(x.mean(1)@teacher>0).long()
            mechanism_enum=Mechanism(mechanism)
            if mechanism_enum.episodic:
                e=x.reshape(-1,2,8,48)
                expected=torch.tensor([_episodic_target(mechanism_enum,p[0],p[1],second_call=bool(j)) for p in e for j in range(2)])
            else:expected=torch.tensor([_target(mechanism_enum,p) for p in x])
            assert torch.equal(expected,y)
            disagreement=float((anchor_labels!=y).float().mean())
            labels.append({'mechanism':mechanism,'examples':len(y),'label_rule_exact':True,
                           'A_B_disagreement_on_B_inputs':disagreement,
                           'equal_weight_joint_accuracy_ceiling_on_these_inputs':1-disagreement/2,
                           'not_a_bound_for_different_input_distributions':True})
            if mechanism_enum.episodic:
                parent=Carrier(19,layout=layout).install('P',row_for(witness('state',layout),lineage='technical',origin='sealed'),seed=21)
                with torch.no_grad():parent.gates['P'].fill_(.5)
                static=copy.deepcopy(parent).install('Q',None,seed=22,static_count=768)
                with torch.no_grad():static.gates['Q'].fill_(.4)
                probe=memory_probe(static,d['b_eval'],slot='Q')
                assert probe['natural_reset_rms']==0 and not probe['state_present']
                all_state=memory_probe(static,d['b_eval'],slot=None)
                assert all_state['state_present'] and all_state['natural_reset_rms']>0
                memory.append({'mechanism':mechanism,'static_Q_invariant':True,
                               'all_state_rms':all_state['natural_reset_rms'],'derangements':8})
    return {'symmetry':symmetry,'descriptor_stability':descriptors,'label_audit':labels,
            'state_interventions':memory,'gate':{'passed':True},
            'limitations':['PAIR has no causal SEQUENCE support','mean state interface is 48-dimensional',
                           'A/B share a task-unaware binary head','descriptor drift is descriptive, no geometry retuning']}


if __name__=='__main__':
    import json
    r=run();put(ART/'task_audit.json',r);print(json.dumps(r,indent=2))
