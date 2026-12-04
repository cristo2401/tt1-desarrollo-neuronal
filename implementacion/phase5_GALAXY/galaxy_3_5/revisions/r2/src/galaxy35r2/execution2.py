"""E2 enables the bit-identical ranking-index optimization, preserving E1."""

from pathlib import Path
from xml.etree import ElementTree

from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from . import execution, learning, ranking_fast
from .common import ART, put

learning.objective = ranking_fast.objective


def main():
    validation = load_json(ART / "ranking_exactness_timing.json")
    digest = file_sha256(Path(ranking_fast.__file__))
    test_path = ART / "tests_ranking_E2.xml"
    suites = ElementTree.parse(test_path).getroot().findall(".//testsuite")
    if not suites or any(int(s.get("failures", 0)) or int(s.get("errors", 0)) for s in suites):
        raise RuntimeError("optimizer-equivalence tests must pass before E2")
    if (
        validation["source_sha256"] != digest
        or not validation["all_registered_targets_checked"]
        or not all(r["bit_identical"] for r in validation["comparisons"])
    ):
        raise RuntimeError("ranking optimization lacks exact validation")
    path = ART / "learning/execution_patch_E2.json"
    payload = {
        "adapter_sha256": file_sha256(Path(__file__)),
        "ranking_sha256": digest,
        "validation_sha256": file_sha256(ART / "ranking_exactness_timing.json"),
        "optimizer_tests_sha256": file_sha256(test_path),
        "change": "CPU discrete pair indices; original floating-point operations/reduction order",
        "objectives_gradients_data_seeds_backends_unchanged": True,
        "new_corrective_fits": 0,
    }
    if path.exists():
        previous = load_json(path)
        if any(previous[k] != v for k, v in payload.items()):
            raise ValueError("execution optimization changed")
    else:
        ledger = load_json(ART / "learning/fit_ledger.json")
        payload["completed_before_E2"] = [
            k for k, v in ledger["fits"].items() if v["status"] == "COMPLETE"
        ]
        put(path, payload)
    return execution.main()


if __name__ == "__main__":
    raise SystemExit(main())
