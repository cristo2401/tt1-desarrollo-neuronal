import time
import json
import subprocess
import torch
from .common import TECH, put, initialize, seed
from .learning import Residual

def benchmark():
    initialize(); rows = []
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available(): continue
        rng = torch.Generator().manual_seed(seed('benchmark'))
        x = torch.randn(1152, 333, generator=rng).to(device)
        y = torch.randn(1152, generator=rng).to(device)
        family = torch.arange(1152, device=device)%2
        m = Residual(1).to(device); opt = torch.optim.AdamW(m.parameters(), foreach=False)
        def step():
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.huber_loss(m(x, family), y).backward(); opt.step()
        for _ in range(20): step()
        if device == 'cuda': torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(200): step()
        if device == 'cuda': torch.cuda.synchronize()
        rows.append({'device': device, 'seconds': time.perf_counter()-began, 'steps': 200})
    return put(TECH/'benchmark.json', {'rows': rows, 'selected': min(rows, key=lambda r: r['seconds'])['device'],
        'organisms': 'cpu', 'workers': 12, 'technical_random_only': True,
        'reason': 'predictor benchmark; organism CPU advantage measured in R2'})

def sandbox_smoke():
    from .isolation import command
    code = '''
import tempfile,json
from pathlib import Path
import numpy as np
import torch
from galaxy46r3 import common,factory,data,learning,features,experiment
from neurodev_galaxy2.twins import module_sha256
from neurodev_galaxy2.durability import load_checkpoint
common.initialize()
with tempfile.TemporaryDirectory() as tmp:
    for mod in (common,factory,learning,experiment): mod.ART=Path(tmp)
    q={'id':'TECHNICAL_SANDBOX_ONLY','layout':'GRID','mechanism':'GRID_MULTISCALE','split':'train'}
    p=data.fresh_root(q,'P'); src=data.fresh_root(q,'Q')
    parent={'query':q,'P':p,'source':src,'parent_hash':module_sha256(data.initial(q,p))}
    b=factory.pool(parent); assert len(b['bank'])==512
    aa=factory.actions(b)
    for a in aa: factory.validate(parent,a)
    rng=np.random.default_rng(71); x=rng.normal(size=(18,333)).astype('float32')
    rows=[{'x':v.tolist(),'y':float(i%9),'residual':float(i%5),'family':i//9,
           'context':str(i//9),'action':str(i)} for i,v in enumerate(x)]
    learning.neural_fit(rows,'RESIDUAL',learning.SEEDS[0],'cpu',steps=26,pause=13)
    learning.neural_fit(rows,'RESIDUAL',learning.SEEDS[0],'cpu',steps=26)
    ck=load_checkpoint(learning.path_for('RESIDUAL',learning.SEEDS[0]),device=torch.device('cpu'))
    assert ck['step']==26
    learning.verify_legacy()
    print(json.dumps({'passed':True,'bank':512,'checkpoint_resume':True,'scientific_data_used':False}))
'''
    r = subprocess.run(command(['-c', code]), text=True, capture_output=True, check=True,
                       env={**__import__('os').environ, 'CUDA_VISIBLE_DEVICES': ''})
    return json.loads(r.stdout)
