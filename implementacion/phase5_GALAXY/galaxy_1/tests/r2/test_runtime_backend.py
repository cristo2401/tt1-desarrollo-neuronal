from __future__ import annotations

import pytest
import torch

from neurodev_galaxy1.r2.backend import compile_verified, copy_parameters
from neurodev_galaxy1.r2.runtime import ExecutionError, ReferenceInterpreter
from neurodev_galaxy1.r2.verify import verify_program

from .helpers import state_transition_program, zero_branch_program


def test_zero_initialized_branch_is_bitwise_neutral_and_trainable() -> None:
    verified = verify_program(zero_branch_program())
    interpreter = ReferenceInterpreter(verified, initialization_seed=17)
    inputs = torch.randn(4, 8, 48, requires_grad=True)
    output = interpreter(inputs).output
    assert torch.equal(output, inputs)
    loss = output.square().mean()
    loss.backward()
    gradients = {name: parameter.grad for name, parameter in interpreter.named_parameters()}
    zero_initialized = next(
        item.name for item in verified.physical_program.parameters if item.init.value == "ZERO"
    )
    gradient = gradients[f"parameters_by_id.{zero_initialized}"]
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


def test_fx_backend_matches_forward_and_gradients() -> None:
    verified = verify_program(zero_branch_program())
    oracle = ReferenceInterpreter(verified, initialization_seed=19)
    compiled = compile_verified(verified, initialization_seed=23)
    copy_parameters(oracle, compiled)
    input_oracle = torch.randn(3, 8, 48, requires_grad=True)
    input_compiled = input_oracle.detach().clone().requires_grad_(True)
    output_oracle = oracle(input_oracle).output
    output_compiled, _ = compiled.forward(input_compiled)
    assert torch.equal(output_oracle, output_compiled)
    torch.autograd.backward((output_oracle.square().sum(),))
    torch.autograd.backward((output_compiled.square().sum(),))
    assert input_oracle.grad is not None
    assert input_compiled.grad is not None
    assert torch.equal(input_oracle.grad, input_compiled.grad)
    oracle_gradients = {
        name.split("parameters_by_id.", 1)[-1]: parameter.grad
        for name, parameter in oracle.named_parameters()
    }
    compiled_gradients = {
        name.split("parameters_by_id.", 1)[-1]: parameter.grad
        for name, parameter in compiled.graph_module.named_parameters()
    }
    assert oracle_gradients.keys() == compiled_gradients.keys()
    for name, gradient in oracle_gradients.items():
        compiled_gradient = compiled_gradients[name]
        assert gradient is not None
        assert compiled_gradient is not None
        assert torch.equal(gradient, compiled_gradient)


def test_state_is_staged_and_fx_backend_matches_transition() -> None:
    verified = verify_program(state_transition_program())
    oracle = ReferenceInterpreter(verified, initialization_seed=29)
    compiled = compile_verified(verified, initialization_seed=31)
    inputs = torch.randn(2, 8, 48)
    oracle_result = oracle(inputs)
    compiled_output, compiled_state = compiled.forward(inputs)
    assert torch.equal(oracle_result.output, compiled_output)
    assert torch.equal(oracle_result.next_state["s0"], compiled_state["s0"])
    assert oracle_result.state_writes == 1
    assert torch.count_nonzero(oracle_result.next_state["s0"]) != 0
    with pytest.raises(ExecutionError, match="frozen"):
        oracle(inputs, frozen=True)


def test_static_resource_report_matches_materialized_parameters() -> None:
    verified = verify_program(zero_branch_program())
    interpreter = ReferenceInterpreter(verified)
    observed = sum(parameter.numel() for parameter in interpreter.parameters())
    assert observed == verified.cost.resident_parameters == 1_152
    assert verified.cost.forward_macs_per_example == 9_216
    assert verified.cost.parameter_bytes == observed * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_differential_smoke() -> None:
    verified = verify_program(zero_branch_program())
    oracle = ReferenceInterpreter(verified, initialization_seed=37).cuda()
    compiled = compile_verified(verified, initialization_seed=41)
    compiled.graph_module.cuda()
    copy_parameters(oracle, compiled)
    inputs = torch.randn(4, 8, 48, device="cuda")
    expected = oracle(inputs).output
    observed, _ = compiled.forward(inputs)
    torch.cuda.synchronize()
    assert torch.equal(expected, observed)
