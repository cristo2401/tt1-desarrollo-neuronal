from neurodev_phase3.homeostasis.hysteresis import HysteresisLatch


def test_hysteresis_prevents_flip_flop() -> None:
    latch = HysteresisLatch(0.7, 0.4)
    assert not latch.update(0.6)
    assert latch.update(0.8)
    assert latch.update(0.6)
    assert latch.update(0.41)
    assert not latch.update(0.39)
