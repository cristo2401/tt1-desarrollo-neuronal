"""Referencia independiente de extremo a extremo para las dos implementaciones matriciales."""
import torch
from red_pura import HERE,build,physical,verified
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from modelos import write


@torch.inference_mode()
def cotejar(architecture,variant):
    net=build(architecture,variant,503).cpu().eval()
    inputs=torch.randn(2,3,32,32)
    ref=BatchedCheckInterpreter(verified(physical(variant))).cpu().eval()
    slot=ref.verified.physical_program.states[0].name

    def evaluate(bank,idx,tokens,state):
        for w in ref.parameters_by_id.values():
            w.copy_(bank.down[idx] if w.shape==(48,8) else bank.up[idx])
        info=ref(tokens,{} if state is None else {slot:state})
        assert (info.output-info.output[:,:1]).abs().max()<1e-5
        return info.output[:,0],info.next_state[slot]

    raw=inputs.reshape(2,3,8,4,8,4).permute(0,2,4,1,3,5).reshape(2,64,48)
    shared=architecture=='compartida'
    # Axes are image, location, program copy, token, channel.
    if shared:
        start=raw[:,:,None,None,:].expand(-1,-1,16,8,-1)
    else:
        start=raw[:,net.first][:,None,:,None,:].expand(-1,-1,-1,8,-1)
    toks=start
    states=None
    for level,bank in enumerate(net.banks):
        batch,sites,n,_,_=toks.shape
        ys,ss=[],[]
        for k in range(n):
            prev=states[:,:,k].reshape(-1,48) if states is not None else None
            y,s=evaluate(bank,k,toks[:,:,k].reshape(-1,8,48),prev)
            ys.append(y.reshape(batch,sites,48))
            ss.append(s.reshape(batch,sites,48))
        z=torch.stack(ys,2)
        if level+1<len(net.banks):
            edge=getattr(net,f'route{level}') if shared else getattr(net,f'edge{level}')[None]
            toks=z.reshape(batch,-1,48)[:,edge]
            if variant=='memoria':
                states=torch.stack(ss,2).reshape(batch,-1,48)[:,edge[:,:,0]]
    expected=net.output(z.reshape(batch,-1))
    actual=net(inputs)
    torch.testing.assert_close(actual,expected,rtol=1e-4,atol=2e-5)
    return float((expected-actual).abs().max())


if __name__=='__main__':
    torch.set_num_threads(2)
    result={f'{a}_{v}':cotejar(a,v) for a in ('local','compartida') for v in ('promedio','maximo','memoria','control_lineal')}
    write(HERE/'resultados'/'equivalencia_redes.json',result)
    print(result)
