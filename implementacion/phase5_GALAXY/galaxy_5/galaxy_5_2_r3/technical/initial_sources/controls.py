from galaxy52.audit import PositiveGRU
from galaxy52.training import measure
from design import panel, ART, put, path_for, load_json
from phenotype import fit

def control_job(q):
    # Human control is trained only after the candidate decision seal.
    assert (ART/'decision_seal.json').exists()
    out=path_for('gru',q)
    if out.exists():return load_json(out)
    import torch
    from neurodev_galaxy2.durability import load_checkpoint
    where=ART/'gru_fits'/q['id']
    m=PositiveGRU(q)
    if (where/'done.json').exists():
        m.load_state_dict(load_checkpoint(where/'model.json',device=torch.device('cpu'))['model'])
    else:
        m=fit(m,q,'B',where,1024)
    return put(out,dict(query=q,metrics={str(d):measure(m,'B',panel(q,'B','outer',d),interventions=True)
                                          for d in (1,2,4)}))
