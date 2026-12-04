import tempfile
import numpy as np
import pytest
import torch
from neurodev_galaxy2.durability import load_checkpoint
from galaxy46r3.common import initialize
from galaxy46r3.learning import neural_fit

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_exact_cuda_resume(tmp_path):
    initialize(); rng=np.random.default_rng(7)
    rows=[{'x':rng.normal(size=333).tolist(),'y':float(i%9),'residual':float(i%5),
           'family':i//9,'context':str(i//9),'action':str(i)} for i in range(18)]
    neural_fit(rows,'RESIDUAL',1,'cuda',steps=26,directory=tmp_path/'full')
    neural_fit(rows,'RESIDUAL',1,'cuda',steps=26,directory=tmp_path/'resume',pause=13)
    neural_fit(rows,'RESIDUAL',1,'cuda',steps=26,directory=tmp_path/'resume')
    a=load_checkpoint(tmp_path/'full/checkpoint.json',device=torch.device('cpu'))
    b=load_checkpoint(tmp_path/'resume/checkpoint.json',device=torch.device('cpu'))
    assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
