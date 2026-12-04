from __future__ import annotations

import pytest

from neurodev_phase5.graph.typed_dag import InvalidTypedGraph, TypedDAG
from neurodev_phase5.modules.primitives import ModuleKind
from neurodev_phase5.modules.registry import (
    ModuleRegistry,
    image_module_spec,
    sequence_module_spec,
    spatial_sequence_adapter_spec,
    vector_module_spec,
)
from neurodev_phase5.modules.tensor_spec import TensorLayout, TensorSpec


def test_module_registry_roundtrip() -> None:
    registry = ModuleRegistry()
    registry.register(vector_module_spec("mlp", ModuleKind.MLP))
    registry.register(sequence_module_spec("gru", ModuleKind.GRU_LITE))
    restored = ModuleRegistry.from_state_dict(registry.state_dict())
    assert restored.state_dict() == registry.state_dict()
    assert type(restored.build("gru")).__name__ == "GRULite"


def test_tensor_spec_compatibility() -> None:
    source = TensorSpec(TensorLayout.BTD, (None, 16, 32), variable_axes=(0,))
    wildcard = TensorSpec(TensorLayout.BTD, (None, None, 32), variable_axes=(0, 1))
    image = TensorSpec(TensorLayout.BCHW, (None, 3, 32, 32), variable_axes=(0,))
    assert source.compatible_with(wildcard)
    assert not source.compatible_with(image)


def test_invalid_edge_is_rejected() -> None:
    graph = TypedDAG()
    graph.add_node(image_module_spec("conv", ModuleKind.CONV2D))
    graph.add_node(sequence_module_spec("gru", ModuleKind.GRU_LITE))
    with pytest.raises(InvalidTypedGraph, match="explicit adapter"):
        graph.propose_edge("conv", "gru")


def test_adapter_is_explicit() -> None:
    graph = TypedDAG()
    graph.add_node(image_module_spec("conv", ModuleKind.CONV2D))
    graph.add_node(spatial_sequence_adapter_spec("adapter"))
    graph.add_node(sequence_module_spec("gru", ModuleKind.GRU_LITE))
    graph.commit_edge(graph.propose_edge("conv", "adapter"))
    graph.commit_edge(graph.propose_edge("adapter", "gru"))
    assert graph.topological_order() == ("conv", "adapter", "gru")
    assert graph.nodes["adapter"].adapter


def test_adapter_cost_is_counted() -> None:
    graph = TypedDAG()
    adapter = spatial_sequence_adapter_spec("adapter", input_channels=8, output_dimension=16)
    graph.add_node(adapter)
    assert graph.adapter_parameters == adapter.signature.cost.parameters
    assert graph.total_parameters == graph.adapter_parameters
