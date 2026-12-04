from __future__ import annotations

import random

from conftest import make_evaluation

from neurodev_phase4.population.selection import (
    assign_pareto_ranks,
    rank_select,
    ranked,
)


def test_rank_selection() -> None:
    evaluations = tuple(
        make_evaluation(f"g{index}", 0, 0.2 * index, descriptor_value=0.2 * index)
        for index in range(1, 5)
    )
    records = ranked(assign_pareto_ranks(evaluations))
    assert records[0].genome_id == "g4"
    selected = [rank_select(records, random.Random(seed)).genome_id for seed in range(20)]
    assert set(selected).issubset({"g1", "g2", "g3", "g4"})
    assert selected.count("g4") >= selected.count("g1")


def test_pareto_assigns_infeasible_to_lower_front() -> None:
    feasible = make_evaluation("feasible", 0, 0.1, feasible=True)
    invalid = make_evaluation("invalid", 0, 1.0, feasible=False)
    records = {item.genome_id: item for item in assign_pareto_ranks((invalid, feasible))}
    assert records["feasible"].pareto_rank < records["invalid"].pareto_rank
