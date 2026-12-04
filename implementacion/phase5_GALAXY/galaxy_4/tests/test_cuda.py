import copy

import pytest
import torch
from galaxy2_r14.core import panels
from galaxy35.training import fit
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.twins import module_sha256

from galaxy4.common import settings
from galaxy4.programs import row_for
from galaxy4.runtime import PatchCarrier, assert_neutral_episode, restore


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('site', ['PRE_BODY', 'POST_BODY'])
def test_cuda_neutrality_and_exact_resume(tmp_path, site):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    genes = (Gene(GeneKind.LINEAR, 8), Gene(GeneKind.ADD_STATE), Gene(GeneKind.WRITE_STATE))
    genome = ProgramGenome(Layout.SEQUENCE, SearchStratum.CROSS_CALL_STATE, genes)
    row = row_for(genome, lineage='technical_cuda_only')
    parent = PatchCarrier(44102, layout='SEQUENCE').install('P', row, seed=44103).to('cuda')
    parent.gates['P'].data.fill_(0.2)
    model = copy.deepcopy(parent)
    model.q_site = site
    model.install('Q', row, seed=44104)
    calls = [torch.randn(8, 8, 48, device='cuda') for _ in range(2)]
    assert assert_neutral_episode(parent, model, calls)['public_and_output_neutral']
    data = panels(44105, 'SEQUENCE_EPISODIC', settings())
    whole, interrupted = copy.deepcopy(model), copy.deepcopy(model)
    kwargs = dict(updates=8, seed=44106, device='cuda', cfg=settings())
    fit(whole, data['b_train'], data['b_qual'], directory=tmp_path/'whole', **kwargs)
    fit(interrupted, data['b_train'], data['b_qual'], directory=tmp_path/'resume', pause_after=4, **kwargs)
    interrupted = copy.deepcopy(model)
    fit(interrupted, data['b_train'], data['b_qual'], directory=tmp_path/'resume', **kwargs)
    assert module_sha256(whole) == module_sha256(interrupted)
    rebuilt, saved = restore(tmp_path/'resume/checkpoint.json', 'cuda')
    assert saved['update'] == 8
    assert module_sha256(rebuilt) == module_sha256(whole)
