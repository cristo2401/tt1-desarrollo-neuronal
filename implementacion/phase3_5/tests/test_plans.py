from __future__ import annotations

from neurodev_phase35.control.plans import build_paired_control_plan
from neurodev_phase35.models.anatomy import ArchitectureSpec, training_macs


def test_yoked_plan_preserves_actions_and_final_anatomy() -> None:
    initial = ArchitectureSpec(3072, 16, 10)
    middle = ArchitectureSpec(3072, 32, 10)
    final = ArchitectureSpec(3072, 64, 10)
    batch = 128
    steps = 1000
    summary = {
        "seed": 7,
        "run_id": "adaptive",
        "batch_size": batch,
        "architecture_initial": initial.to_dict(),
        "architecture_final": final.to_dict(),
        "training_macs_total": training_macs(initial, batch) * 500
        + training_macs(middle, batch) * 500,
        "growth_events": [
            {"step": 300, "action": "WIDEN", "target_spec": middle.to_dict(), "committed": True},
            {"step": 700, "action": "WIDEN", "target_spec": final.to_dict(), "committed": True},
        ],
    }
    plan = build_paired_control_plan(
        summary,
        total_steps=steps,
        minimum_gap_steps=100,
        compute_relative_tolerance=0.05,
        search_samples=10000,
        maximum_width=64,
        hard_parameter_cap=8_000_000,
    )
    assert len(plan.yoked_schedule) == 2
    assert plan.yoked_schedule[0].step >= 100
    assert plan.yoked_schedule[-1].step <= 900
    assert plan.yoked_schedule[-1].target_spec == final
    assert initial.width <= plan.compute_matched_spec.width <= final.width
