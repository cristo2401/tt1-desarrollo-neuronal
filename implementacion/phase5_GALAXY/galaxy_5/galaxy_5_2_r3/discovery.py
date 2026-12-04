"""Prospective discovery supplement, with equal budgets for all six libraries."""
import torch
import numpy as np
from design import path_for,load_json,put,seed
from galaxy52r2.factory import generate,stratified
from phenotype import get_parent
from screen import assay

def pool(q):
    path=path_for('discovery_bank',q)
    if path.exists():return load_json(path)
    raw=generate(q,'RAW')
    indices,propensity=stratified(raw['bank'],16,8,torch.Generator().manual_seed(seed(q['id'],'menu')))
    arms=[dict(row=raw['bank'][i]['program']) for i in indices]
    return put(path,dict(query=q,attempts=raw['attempts'],rejects=raw['rejected'],
        propensity=propensity,triples=[dict(init=seed(q['id'],i),arms=[arm]) for i,arm in enumerate(arms)]))

def experience(q,device):
    path=path_for('discovery_experience',q)
    if path.exists():return load_json(path)
    bank=load_json(path_for('discovery_bank',q))
    results=assay(q,bank,get_parent(q),device)
    utility=np.asarray(results['correct']).sum(1)/sum(results['n'])
    examples=[]
    for score,t in zip(utility,bank['triples']):
        row=t['arms'][0]['row']
        examples.append(dict(id=row['program_sha256'],program=row,utility=float(score)))
    return put(path,dict(query=q,examples=examples))
