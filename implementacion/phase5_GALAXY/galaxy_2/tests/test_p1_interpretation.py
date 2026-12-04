"""Analysis-only checks: missing controls and search-lineage units stay explicit."""

import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "tools/interpret_discovery_p1.py"
spec = importlib.util.spec_from_file_location("p1_interpretation", path)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_missing_controls_are_not_zero():
    result = review.describe([None, 0.2, None, -0.1])
    assert result["n"] == 2
    assert result["mean"] == pytest.approx(0.05)
    assert result["positive"] == result["negative"] == 1
    assert review.describe([None]) == {"n": 0, "mean": None}


def test_constant_hierarchical_lineages():
    rows = [{"mechanism": str(m), "effect": 0.125} for m in range(12) for _ in range(4)]
    result = review.interval(rows, "effect")
    assert result["n"] == 48
    assert result["exploratory_unadjusted_95_interval"] == [0.125, 0.125]


def test_contexts_cannot_be_counted_as_independent_lineages():
    rows = [{"mechanism": str(m), "effect": 0.125} for m in range(12) for _ in range(12)]
    with pytest.raises(AssertionError):
        review.interval(rows, "effect")


def test_grouping_keeps_missing_denominators():
    rows = [{"method": "A", "effect": None}, {"method": "B", "effect": 0.0}]
    result = review.grouped(rows, "method", ["effect"])
    assert result["A"]["effect"]["n"] == 0
    assert result["B"]["effect"]["n"] == 1
    assert result["B"]["effect"]["zero"] == 1
