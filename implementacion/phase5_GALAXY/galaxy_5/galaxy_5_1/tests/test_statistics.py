import pytest
from galaxy51.common import design
from galaxy51.audit import contrast, hit


def test_context_bootstrap_constant_paired_effect():
    rows = []
    for q in design():
        rows += [
            dict(query=q, policy="LEARNED", final_mean=0.81),
            dict(query=q, policy="ISOLATE", final_mean=0.8),
        ]
    r = contrast(rows, "LEARNED", "ISOLATE", "final_mean")
    assert r["n"] == 32
    assert r["mean_pp"] == pytest.approx(1.0)
    assert r["ci95_pp"] == pytest.approx([1.0, 1.0])
    assert r["unit"] == "context"


def test_censored_recovery_is_not_zero():
    c = [
        dict(update=i, tasks={"A": dict(accuracy=0.7)})
        for i in (0, 32, 64, 128, 256, 512)
    ]
    r = hit(c, "A", 0.8)
    assert r["censored"] and not r["reached"] and r["updates"] is None
    assert hit(c, "A", 0.6)["updates"] == 0
