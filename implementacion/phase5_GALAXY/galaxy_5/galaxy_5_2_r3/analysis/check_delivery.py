"""Post-campaign checks using the stored records, independently of the selector."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "v2"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(path):
    paths = read(path)["files"]
    for name, expected in paths.items():
        assert digest(Path(name)) == expected, name
    return len(paths)


def spelling(arm):
    builder = arm["row"]["builder"]
    return [dict(gene=g, edge=e) for g, e in zip(builder["base"]["genes"], builder["edges"], strict=True)]


def bag(tokens):
    return Counter(json.dumps(t, sort_keys=True) for t in tokens)


def inspect_design():
    registries = {}
    source_sets = {}
    eligible = {}
    for p in sorted((ART / "libraries").glob("*.json")):
        rep = int(p.stem)
        source_sets[rep] = set()
        for family, group in read(p)["families"].items():
            key = (rep, family)
            registries[key] = {m["id"]: m for m in group["macros"]}
            eligible[str(key)] = sum(len(bag(m["tokens"])) > 1 and all(t["gene"]["kind"] != "LINEAR"
                                      for t in m["tokens"]) for m in group["macros"])
            for m in group["macros"]:
                assert m["support"] == len(m["sources"]) >= 3
                source_sets[rep].update(m["sources"])
    for group, sources in source_sets.items():
        assert all(sources.isdisjoint(s) for g, s in source_sets.items() if g != group)
    prior = set(read(ART / "sources.json")["hashes"])
    counts = {}
    for stage, quota in (("TRAIN", 48), ("CAL", 24), ("EVAL", 48)):
        paths = list((ART / "banks").glob(f"*_{stage}_*.json"))
        assert len(paths) == quota
        current = set()
        for p in paths:
            bank = read(p)
            q = bank["query"]
            assert len(bank["triples"]) == 12
            for t in bank["triples"]:
                parent, ordered, shuffle = map(spelling, t["arms"])
                macro = registries[q["rep"], q["layout"]][t["macro"]]["tokens"]
                site, end = t["site"], t["site"] + len(macro)
                assert ordered == parent[:site] + macro + parent[site:]
                assert shuffle[:site] + shuffle[end:] == parent
                assert shuffle[site:end] != macro and bag(shuffle[site:end]) == bag(macro)
                current.update(a["row"]["program_sha256"] for a in t["arms"])
        assert current.isdisjoint(prior)
        counts[stage] = dict(contexts=quota, triples=12 * quota, unique_physical_programs=len(current))
        prior.update(current)
    for p in (ART / "models").glob("*.json"):
        model = read(p)
        assert len(set(model["train"])) == 8 and all("_TRAIN_" in k for k in model["train"])
        assert len(set(model["cal"])) == 4 and all("_CAL_" in k for k in model["cal"])
    assert len(list((ART / "models").glob("*.json"))) == 6
    return dict(stages=counts, eligible_macros=eligible)


def inspect_eval():
    metrics = []
    retained = []
    differences = []
    menu_oracles = {"SET": [], "GRID": []}
    selection = Counter()
    for path in sorted((ART / "decisions").glob("*.json")):
        d = read(path)
        inner = read(ART / "screen" / path.name)
        outer = read(ART / "external_screen" / path.name)
        audit = read(ART / "audit" / path.name)
        expected = set(d["long"].values()) | {-1}
        assert set(map(int, audit["results"])) == expected
        for p, policy in d["policies"].items():
            menu = policy["menu"]
            assert len(set(menu)) == 3 and all(i % 3 == (0 if p == "RAW" else 1) for i in menu)
            assert menu[-1] // 3 == d["policies"]["BASE"]["menu"][-1] // 3
            best = max([sum(inner["n"]) // 2] + [sum(inner["correct"][i]) for i in menu])
            win = policy["winner"]
            assert (win == -1 and best * 2 == sum(inner["n"])) or (win in menu and sum(inner["correct"][win]) == best)
        grouped = {}
        for name, i in d["long"].items():
            r = audit["results"][str(i)]
            for k in ("1", "2", "4"):
                panel = r["B"][k]
                assert panel["reset_exact_chance"] and panel["sham_exact"] and panel["swap_exact"]
                assert panel["reset"]["final_correct"] * 2 == panel["reset"]["final_n"]
            grouped[name] = mean(r["B"][k]["intact"]["final_correct"] / r["B"][k]["intact"]["final_n"] for k in ("1", "2"))
        delta = grouped["CONTEXT"] - grouped["BASE"]
        differences.append(delta)
        selection["different_winner"] += d["long"]["CONTEXT"] != d["long"]["BASE"]
        selection["context_wins"] += delta > 0
        selection["base_wins"] += delta < 0
        selection["ties"] += delta == 0
        selection["context_noop"] += d["long"]["CONTEXT"] == -1
        selection["base_noop"] += d["long"]["BASE"] == -1
        selection["fallback"] += d["policies"]["CONTEXT"]["fallback"]
        r = audit["results"][str(d["long"]["CONTEXT"])]
        retained.append((r["A_after"] - audit["initial_A"])/1024)
        acc = [sum(scores[:2]) / sum(outer["n"][:2]) for scores in outer["correct"]]
        family = d["query"]["layout"]
        menu_oracles[family].append(max([.5] + acc[1::3]))
        metrics.append(dict(family=family, rule=d["query"]["rule"], **grouped))
    summary = read(ART / "summary.json")
    assert len(metrics) == 48
    assert abs(summary["primary"]["mean"] - mean(differences)) < 1e-12
    assert abs(summary["retention"]["mean"] - mean(retained)) < 1e-12
    groups = {}
    for family in ("SET", "GRID"):
        for rule in (0, 1):
            rows = [r for r in metrics if r["family"] == family and r["rule"] == rule]
            groups[f"{family}_{rule}"] = {p: mean(r[p] for r in rows) for p in ("BASE", "CONTEXT")}
    return dict(selection=dict(selection), by_rule=groups,
                outer_readout_bank_oracle={k: mean(v) for k, v in menu_oracles.items()})


def run():
    completion = read(ART / "complete.json")
    assert completion["delivery_sha"] == digest(ART / "delivery.json")
    verified = {name: verify_manifest(ART / (name + ".json"))
                for name in ("protocol_seal", "choices_seal", "decision_seal", "delivery")}
    verified["original_R2_delivery"] = verify_manifest(ROOT.parent / "galaxy_5_2_r2" / "auditor_artifacts" / "delivery_manifest.json")
    verified_inputs = inspect_design()
    results = inspect_eval()
    choices = (ART / "choices_seal.json").stat().st_mtime_ns
    fitted = (ART / "decision_seal.json").stat().st_mtime_ns
    assert choices < fitted < min(p.stat().st_mtime_ns for p in (ART / "external_screen").glob("*.json"))
    data = dict(verified_files=verified, **verified_inputs, **results)
    out = ROOT / "technical" / "audit.json"
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    run()
