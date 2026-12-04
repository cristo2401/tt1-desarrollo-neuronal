"""Life-clustered coverage, injury and compensation from committed time-zero twin scores."""
import numpy as np
from scipy.stats import spearmanr

from campaign_r8 import seal
from common53 import PANELS, check
from neurodev_galaxy2.durability import load_json, save_json
from sensors53 import DOMAINS

from lesions import require
from streams60 import MODES, MOMENTS, OUT, ROOT, THRESHOLD, eligible, random_stream, unit_path


ARMS = ("delete", "cut", "random", "sleep", "wake", "restore")
N_BOOT = 10_000


def extract(panel):
    records = []
    historical = {"historical_readouts": 0, "historical_predictions": 0}
    for life in range(24):
        public = load_json(unit_path("selection", panel, life))
        scored = load_json(unit_path("scores", panel, life))
        require(scored["cases"].keys() == public["cases"].keys() and len(scored["cases"]) == 32, "Missing cases")
        for key in historical:
            historical[key] += scored["audit"][key]
        for key, row in public["cases"].items():
            task = row["task"]
            scores = scored["cases"][key]
            baseline = np.array(scores["sham"]["fixed"]["accuracy"])
            target = row["chance"] + THRESHOLD
            r = {**row, "life": life, "domain": DOMAINS[task // 2], "judge_before": baseline[task],
                 "judge_learned": bool(eligible(baseline[task], target)), "judge_damage": False,
                 "judge_positive": False, "free_positive": False, "effects": {}}
            for arm in ARMS:
                if arm not in scores:
                    continue
                effects = {}
                for mode in MODES:
                    original = np.asarray(scores["sham"][mode]["accuracy"])
                    after = np.asarray(scores[arm][mode]["accuracy"])
                    drop = original - after
                    effects[f"{mode}_target"] = drop[task]
                    others = np.delete(drop, task)
                    effects[f"{mode}_collateral"] = others.mean()
                    effects[f"{mode}_worst"] = others.max()
                    effects[f"{mode}_after"] = after[task]
                effects["compensation"] = effects["fixed_target"] - effects["free_target"]
                r["effects"][arm] = effects
            if row["present"]:
                delta = r["effects"]["delete"]
                r["judge_damage"] = bool(eligible(delta["fixed_target"], THRESHOLD))
                r["judge_positive"] = r["judge_learned"] and r["judge_damage"]
                r["free_positive"] = bool(eligible(scores["sham"]["free"]["accuracy"][task], target)
                                           and eligible(delta["free_target"], THRESHOLD))
                r["substitute"] = scores["delete"]["free"]["branches"][task] is not None
            records.append(r)
    return records, historical


def counts(rows):
    selected = [r for r in rows if r["selected"]]
    confirmed = [r for r in selected if r["judge_positive"]]
    missed = sum(r["judge_positive"] and not r["selected"] for r in rows)
    return dict(attempts=len(rows), branch=sum(r["present"] for r in rows),
                public_learned=sum(r["anchor"] for r in rows), selected=len(selected),
                judge_learned=sum(r["judge_learned"] for r in rows),
                judge_damage=sum(r["judge_damage"] for r in rows), judge_positive=len(confirmed) + missed,
                confirmed=len(confirmed), false_positive=len(selected) - len(confirmed), missed=missed,
                confirmed_lives=len({r["life"] for r in confirmed}),
                free_still_positive=sum(r["free_positive"] for r in confirmed),
                selected_with_random=sum("random" in r["effects"] for r in selected),
                selected_random_same_storage=sum("random" in r["effects"] and r["location"] == r["other_location"]
                                                 for r in selected),
                selected_with_substitute=sum(r["substitute"] for r in selected))


def estimate(lives, values, draws):
    if not len(lives):
        return {"mean": None, "ci": None, "n": 0}
    lives = np.asarray(lives)
    values = np.asarray(values, dtype=float)
    numerators = np.bincount(lives, weights=values, minlength=24)
    denominators = np.bincount(lives, minlength=24)
    denominators_boot = draws @ denominators
    valid = denominators_boot > 0
    samples = (draws[valid] @ numerators) / denominators_boot[valid]
    return {"mean": float(values.mean()), "ci": np.quantile(samples, [.025, .975]).tolist(), "n": len(values)}


def summarize(rows, draws, full=True):
    selected = [r for r in rows if r["selected"]]
    verified = [r for r in selected if r["judge_positive"]]
    def mean(group, fn):
        return estimate([r["life"] for r in group], [fn(r) for r in group], draws)
    out = {"counts": counts(rows),
           "eligible_rate": mean(rows, lambda r: r["selected"]),
           "confirmation": mean(selected, lambda r: r["judge_positive"]),
           "sensitivity": mean([r for r in rows if r["judge_positive"]], lambda r: r["selected"]),
           "surviving_damage": mean(verified, lambda r: r["free_positive"]),
           "pre_accuracy": mean(selected, lambda r: r["judge_before"]),
           "tag_replay": mean(selected, lambda r: r["tag_replay"]),
           "routed_contexts": mean(selected, lambda r: r["sharing"])}
    arms = ARMS if full else ("delete",)
    out["effects"] = {}
    for arm in arms:
        valid = [r for r in selected if arm in r["effects"]]
        fields = ("fixed_target", "free_target", "fixed_after", "free_after", "fixed_collateral",
                  "free_collateral", "fixed_worst", "free_worst", "compensation")
        out["effects"][arm] = {f: mean(valid, lambda r: r["effects"][arm][f]) for f in fields}
    same = [r for r in selected if "random" in r["effects"]]
    out["directed_minus_random"] = {
        mode: mean(same, lambda r: r["effects"]["delete"][mode + "_target"] - r["effects"]["random"][mode + "_target"])
        for mode in MODES}
    return out


def rank_index(values, lives):
    unique, inverse = np.unique(values, return_inverse=True)
    freq = np.zeros((24, len(unique)))
    np.add.at(freq, (lives, inverse), 1)
    return freq, inverse


def weighted_ranks(index, block):
    freq, inverse = index
    totals = block @ freq
    midranks = np.cumsum(totals, axis=1) - .5 * (totals - 1)
    return midranks[:, inverse]


def correlation(rows, draws):
    """Re-rank including ties at every bootstrap, with complete lives as sampling units."""
    n = len(rows)
    x = [r["support_drop"] for r in rows]
    y = [r["effects"]["delete"]["fixed_target"] for r in rows]
    if n < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"rho": None, "ci": None, "n": n}
    lives = np.array([r["life"] for r in rows])
    ix, iy = rank_index(x, lives), rank_index(y, lives)
    intervals = []
    for block in np.array_split(draws, 50):
        weights = block[:, lives]
        center = (weights.sum(1, keepdims=True) + 1) / 2
        dx, dy = weighted_ranks(ix, block) - center, weighted_ranks(iy, block) - center
        denom = np.sqrt((weights * dx**2).sum(1) * (weights * dy**2).sum(1))
        ok = denom > 0
        intervals.extend(((weights * dx * dy).sum(1)[ok] / denom[ok]).tolist())
    return {"rho": float(spearmanr(x, y).statistic), "ci": np.quantile(intervals, [.025, .975]).tolist(), "n": n}


def predictors(rows):
    return np.asarray([[1., *(r["domain"] == d for d in DOMAINS[1:]), r["capacity"], r["anchor_score"],
                        r["norm"], r["branch_replay"] / r["replay"], r["support_drop"]] for r in rows])


def transfer(train, test, draws):
    x, z = predictors(train), predictors(test)
    y = np.array([r["effects"]["delete"]["fixed_target"] for r in train])
    actual = np.array([r["effects"]["delete"]["fixed_target"] for r in test])
    lives = [r["life"] for r in test]
    errors = []
    out = {}
    for key, size in (("baseline", x.shape[1] - 1), ("plus_silencing", x.shape[1])):
        coef, _, _, _ = np.linalg.lstsq(x[:, :size], y, rcond=None)
        predicted = np.clip(z[:, :size] @ coef, -1, 1)
        err = np.abs(predicted - actual)
        errors.append(err)
        out[key] = estimate(lives, err, draws)
    out["mae_saved"] = estimate(lives, errors[0] - errors[1], draws)
    return out


def analyze():
    check(OUT / "score_seal.json")
    end = OUT / "analysis_seal.json"
    if end.exists():
        check(end)
        return
    records, audits, draws = {}, {}, {}
    for panel in PANELS:
        records[panel], audits[panel] = extract(panel)
        draws[panel] = random_stream("life bootstrap", panel).multinomial(24, [1 / 24] * 24, size=N_BOOT)
    out = {"scope": "historical_instrument_calibration", "lives_per_panel": 24,
           "bootstrap_per_panel": N_BOOT, "historical_audit": audits, "moments": {}}
    for moment in MOMENTS:
        groups = {p: [r for r in records[p] if r["moment"] == moment] for p in PANELS}
        observed = {p: [r for r in groups[p] if r["present"]] for p in PANELS}
        panels = {}
        for panel, other in (PANELS, PANELS[::-1]):
            rows = groups[panel]
            sample = draws[panel]
            sub = summarize(rows, sample)
            sub["by_domain"] = {d: summarize([r for r in rows if r["domain"] == d], sample, False) for d in DOMAINS}
            sub["by_capacity"] = {str(c): counts([r for r in rows if r["capacity"] == c]) for c in (1, 2)}
            sub["by_location"] = {k: counts([r for r in rows if r.get("location") == k]) for k in ("live", "cold", None)}
            sub["by_location"]["missing"] = sub["by_location"].pop(None)
            sub["blocks"] = {"pilot": counts([r for r in rows if r["life"] < 4]),
                             "extension": counts([r for r in rows if r["life"] >= 4])}
            sub["support_vs_judge"] = correlation(observed[panel], sample)
            sub["within_domain_correlation"] = {d: correlation([r for r in observed[panel] if r["domain"] == d], sample)
                                                 for d in DOMAINS}
            sub["mae_from_other_panel"] = transfer(observed[other], observed[panel], sample)
            panels[panel] = sub
        out["moments"][moment] = panels
    path = OUT / "summary.json"
    save_json(path, out)
    seal(end, [OUT / "score_seal.json", OUT / "score_design.json", ROOT / "analysis60.py", path])
    print("Cobertura, daño, compensación y correlaciones por vida guardados.", flush=True)
