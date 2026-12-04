"""Read-only status spanning collection, probes and evaluator fitting."""

import json

from neurodev_galaxy2.durability import load_checkpoint, load_json

from .common import ART


def status():
    result = {}
    for name in (
        "session_ledger",
        "pilot_establishment_gate",
        "pilot_completed",
        "development_completed",
        "features_completed",
        "state_diagnostics",
        "learning/live_status",
        "learning/status",
    ):
        path = ART / (name + ".json")
        if path.exists():
            result[name] = load_json(path)
    ledger = ART / "learning/fit_ledger.json"
    if ledger.exists():
        value = load_json(ledger)
        result["fits"] = {
            "new": len(value["fits"]),
            "cumulative": 207 + len(value["fits"]),
            "complete": sum(v["status"] == "COMPLETE" for v in value["fits"].values()),
            "incomplete": [],
        }
        for name, fit in value["fits"].items():
            if fit["status"] != "COMPLETE":
                checkpoint = ART / "learning" / name / "checkpoint.json"
                progress = {"name": name, **fit}
                if checkpoint.exists():
                    saved = load_checkpoint(checkpoint, device="cpu")
                    progress.update(epoch=saved["epoch"], phase=saved["phase"])
                result["fits"]["incomplete"].append(progress)
    for path, label in ((ART / "features", "feature_pools_on_disk"),):
        if path.exists():
            result[label] = sum(1 for _ in path.glob("*.json"))
    result["reserved_cohort_opened"] = False
    return result


if __name__ == "__main__":
    print(json.dumps(status(), ensure_ascii=False, indent=2))
