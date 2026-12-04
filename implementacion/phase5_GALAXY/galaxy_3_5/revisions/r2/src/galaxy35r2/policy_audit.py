"""Secondary matched-control and exposure accounting; no new fits or promotions."""

from galaxy35.analysis import choose, uniform
from galaxy35r1.analysis import size_order
from neurodev_galaxy2.durability import load_json

from .analysis import interval, weighted_mean
from .common import ART, put, verify_freeze


def run():
    verify_freeze()
    pools = load_json(ART / "learning/pools.json")["pools"]
    report = {}
    size = [choose(p, size_order(p)) for p in pools]
    for path in sorted((ART / "learning").glob("C*_OOF_rankings.json")):
        name = path.name.split("_")[0]
        rankings = load_json(path)["records"]
        if [r["query"] for r in rankings] != [p["query"] for p in pools]:
            raise ValueError("OOF ranking order differs from audited pools")
        choices = [choose(p, r["order"]) for p, r in zip(pools, rankings, strict=True)]
        result = {
            "B": weighted_mean([r["B"] for r in choices], pools),
            "vs_P_B": interval(
                [
                    r["B"] - p["P"]["outer"]["B"]["accuracy"]
                    for r, p in zip(choices, pools)
                ],
                pools,
            ),
            "vs_P_A": interval(
                [
                    r["A"] - p["P"]["outer"]["A"]["accuracy"]
                    for r, p in zip(choices, pools)
                ],
                pools,
            ),
            "vs_uniform_B": interval(
                [r["B"] - uniform(p)["B"] for r, p in zip(choices, pools)], pools
            ),
            "acceptance_fraction": weighted_mean(
                [r["choice"] is not None for r in choices], pools
            ),
            "decision_change_vs_size": weighted_mean(
                [a["choice"] != b["choice"] for a, b in zip(choices, size)], pools
            ),
            "operational_arm_updates": 3 * 256,
            "exhaustive_audit_is_not_operational_cost": True,
        }
        for label in ("PARAMETER_STATIC", "MAC_STATIC"):
            differences, covered = [], []
            for pool, ranking, choice in zip(pools, rankings, choices, strict=True):
                alternatives = [
                    pool["candidates"][i]["static"][label] for i in ranking["order"][:2]
                ]
                if any(v is None for v in alternatives):
                    continue
                best = pool["P"]
                for candidate in alternatives:
                    if candidate["inner"]["accuracy"] > best["inner"]["accuracy"]:
                        best = candidate
                differences.append(choice["B"] - best["outer"]["B"]["accuracy"])
                covered.append(pool)
            result[label] = {
                "coverage": len(covered),
                "vs_same_proposals_static": interval(differences, covered),
            }
        report[name] = result
    return put(
        ART / "policy_audit.json",
        {
            "policies": report,
            "new_fits": 0,
            "secondary_descriptive_not_confirmatory": True,
            "selection_gate_unchanged": True,
        },
    )


if __name__ == "__main__":
    print(run())
