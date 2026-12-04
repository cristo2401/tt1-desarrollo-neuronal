"""Compara el núcleo vectorizado con la expansión física original, en precisión FP32."""
import torch
from red_pura import MacroBank,PLANS,physical,verified,SoloDiccionario
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter


def audit():
    torch.set_num_threads(2)
    errors={}
    for variant in PLANS:
        row=physical(variant)
        ref=BatchedCheckInterpreter(verified(row),initialization_seed=503)
        torch.manual_seed(24)
        bank=MacroBank(1,1,variant)
        vals=list(ref.parameters_by_id.values())
        with torch.no_grad():
            for p in vals:
                if p.shape==(48,8):p.copy_(bank.down[0])
                elif p.shape==(8,48):p.copy_(bank.up[0])
                else:raise ValueError(p.shape)
        a=torch.randn(5,1,8,48,dtype=torch.float32,requires_grad=True)
        state=torch.randn(5,1,48,dtype=torch.float32) if variant=='memoria' else torch.zeros(5,1,48,dtype=torch.float32)
        b=a.detach().clone().requires_grad_()
        state=state.float()
        got,gs=bank(a,state)
        expected=ref(b[:,0],{'s0':state[:,0]})
        loss_ref=(expected.output[:,0].square().sum()+expected.next_state['s0'].square().sum())
        loss=(got.square().sum()+gs.square().sum())
        loss.backward()
        loss_ref.backward()
        err=(got[:,0,None,:]-expected.output).abs().max().item()
        se=(gs[:,0]-expected.next_state['s0']).abs().max().item()
        ge=(a.grad-b.grad).abs().max().item()
        pe=max((p.grad-(bank.down.grad[0] if p.shape==(48,8) else bank.up.grad[0])).abs().max().item() for p in ref.parameters_by_id.values())
        assert max(err,se)<1e-5 and ge<1e-4,(variant,err,se,ge,pe)
        for param in ref.parameters_by_id.values():
            expected_grad=bank.down.grad[0] if param.shape==(48,8) else bank.up.grad[0]
            torch.testing.assert_close(param.grad,expected_grad,rtol=3e-5,atol=1e-4)
        net=SoloDiccionario(variant,503)
        yy=net(torch.randn(24,3,32,32))
        torch.nn.functional.cross_entropy(yy,torch.arange(24)).backward()
        for _ in range(12):
            if all(p.grad is not None and torch.count_nonzero(p.grad)==p.numel() for p in net.parameters()): break
            torch.nn.functional.cross_entropy(net(torch.randn(32,3,32,32)),torch.arange(32)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()),variant
        for layer in net.banks:
            assert (layer.down.grad.abs().sum((1,2))>0).all() and (layer.up.grad.abs().sum((1,2))>0).all(),variant
        errors[variant]=dict(output=err,state=se,input_gradient=ge,weight_gradient=pe,
                             nonzero_gradient_parameters=sum(int(torch.count_nonzero(p.grad)) for p in net.parameters()),program_sha256=row['program_sha256'])
    return errors


if __name__=='__main__':
    print(audit())
