from __future__ import annotations

import torch

from neurodev_phase588.models import RLSensor, TemporalSensor, TextSensor, VisionSensor


def test_modal_sensors_produce_common_token_contract() -> None:
    assert TextSensor()("text20", torch.randn(2, 4096)).shape == (2, 8, 16)
    assert TemporalSensor()("har", torch.randn(2, 1152)).shape == (2, 8, 16)
    vision = VisionSensor()
    assert vision("k49lt", torch.randn(2, 784)).shape == (2, 8, 16)
    assert vision("cifar100", torch.randn(2, 3072)).shape == (2, 8, 16)
    rl = RLSensor()
    assert rl("cartpole", torch.randn(2, 4)).shape == (2, 8, 16)
    assert rl("acrobot", torch.randn(2, 6)).shape == (2, 8, 16)
