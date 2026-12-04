"""Descriptive stratification only; never consulted by the promotion gate."""

from collections import defaultdict

from galaxy35.analysis import choose
from galaxy35r1.analysis import size_order
from neurodev_galaxy2.durability import load_json

from .analysis import collect, weighted_mean
from .common import ART, put, verify_freeze


def run():
    verify_freeze()
    pools, _, _ = collect(load_json(ART / "catalog.json"), pilot=False)
    groups = defaultdict(list)
    for pool in pools:
        pB = pool["P"]["outer"]["B"]["accuracy"]
        pA = pool["P"]["outer"]["A"]["accuracy"]
        chosen = choose(pool, size_order(pool))
        for candidate in pool["candidates"]:
            if not candidate["valid"]:
                continue
            item = {
                "pool": pool,
                "B": candidate["outer_B"] - pB,
                "A": candidate["outer_A"] - pA,
                "vs_parameter_static": candidate["outer_B"]
                - candidate["static"]["PARAMETER_STATIC"]["outer"]["B"]["accuracy"],
                "size_accepts": float(chosen["choice"] is not None),
            }
            for axis, value in (
                ("layout", pool["query"]["layout"]),
                ("mechanism", pool["query"]["mechanism"]),
                ("Q_category", candidate["program"]["category"]),
                ("Q_parameters", candidate["program"]["target_parameters"]),
                ("pool_type", pool["query"]["pool_type"]),
            ):
                groups[(axis, str(value))].append(item)
    result = []
    for (axis, value), rows in sorted(groups.items()):
        ps = [r["pool"] for r in rows]
        result.append(
            {
                "axis": axis,
                "value": value,
                "candidate_observations": len(rows),
                "independent_blocks": len({p["query"]["block"] for p in ps}),
                **{
                    key: weighted_mean([r[key] for r in rows], ps)
                    for key in ("B", "A", "vs_parameter_static", "size_accepts")
                },
            }
        )
    return put(
        ART / "heterogeneity.json",
        {
            "strata": result,
            "descriptive_only": True,
            "not_used_for_model_or_gate_selection": True,
            "new_fits": 0,
        },
    )


if __name__ == "__main__":
    print(run())
