from __future__ import annotations

import torch
from neurodev_phase5sol.primitives import PrimitiveLayout
from neurodev_phase5sol1.arena import Capability, CapabilityDataset, DiscoverySplit

from neurodev_galaxy0.arena import FEATURE_NAMES, primitive_from_visible, visible_probe_signature
from neurodev_galaxy0.contracts import ActionKind, Galaxy0Config, legal_actions


def test_config_and_action_masks_are_closed() -> None:
    config = Galaxy0Config(discovery_seeds=(1,), evaluation_seeds=(2,))
    assert len(config.sha256()) == 64
    sequence = legal_actions(PrimitiveLayout.SEQUENCE)
    assert ActionKind.NOOP in sequence
    assert ActionKind.CAUSAL_CONV1D in sequence
    assert ActionKind.CAUSAL_ATTENTION in sequence
    assert ActionKind.GLOBAL_ATTENTION not in sequence
    assert ActionKind.GRID_CONV2D not in sequence
    assert legal_actions(PrimitiveLayout.GRID)[0] is ActionKind.NOOP


def test_visible_signature_has_no_metadata_and_is_deterministic() -> None:
    dataset = CapabilityDataset(
        DiscoverySplit.INNER_PROBE,
        generation_seed=91,
        pairs_per_capability=4,
        capabilities=(Capability.DISTANT_BINDING,),
    )
    first = visible_probe_signature(dataset)
    second = visible_probe_signature(dataset)
    assert first == second
    assert len(first.values) == len(FEATURE_NAMES)
    assert all("capability" not in name for name in FEATURE_NAMES)
    assert set(first.to_dict()) == {"schema", "values"}


def test_primitive_conversion_preserves_fixed_abi() -> None:
    dataset = CapabilityDataset(
        DiscoverySplit.TRAIN,
        generation_seed=12,
        pairs_per_capability=2,
        capabilities=(Capability.LOCAL_2D,),
    )
    samples = [dataset[index] for index in range(len(dataset))]
    batch = {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}
    primitive = primitive_from_visible(batch, torch.device("cpu"))
    assert primitive.values.shape == (4, 8, 48)
    assert bool((primitive.layout == int(PrimitiveLayout.GRID)).all())
