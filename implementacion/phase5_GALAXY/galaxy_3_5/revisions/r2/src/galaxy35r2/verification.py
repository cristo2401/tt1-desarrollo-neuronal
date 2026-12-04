"""Delivery audit without changing any scientific record."""

import json
import tarfile
from pathlib import Path
from xml.etree import ElementTree

from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.provenance import file_sha256

from .common import ART, ROOT, verify_freeze


def run(delivery=False):
    manifests = [
        verify_freeze(),
        load_json(ART / "feature_freeze.json"),
        load_json(ART / "learning/freeze.json"),
    ]
    sources = {}
    for manifest in manifests:
        for name, digest in manifest["files"].items():
            if file_sha256(Path(name)) != digest:
                raise AssertionError("frozen source mismatch: " + name)
            sources[name] = digest
    for name, digest in load_json(ART / "learning/dataset_freeze.json").items():
        if file_sha256(ART / "learning" / name) != digest:
            raise AssertionError("frozen dataset metadata mismatch")
    for name, source in (("E1", "execution.py"), ("E2", "execution2.py")):
        patch = load_json(ART / "learning" / ("execution_patch_" + name + ".json"))
        path = ROOT / "src/galaxy35r2" / source
        if file_sha256(path) != patch["adapter_sha256"]:
            raise AssertionError("execution adapter changed")
        sources[str(path)] = patch["adapter_sha256"]
    fast = ROOT / "src/galaxy35r2/ranking_fast.py"
    if (
        file_sha256(fast)
        != load_json(ART / "learning/execution_patch_E2.json")["ranking_sha256"]
    ):
        raise AssertionError("ranking optimization changed")
    sources[str(fast)] = file_sha256(fast)
    diagnostic = ROOT / "src/galaxy35r2/diagnostics.py"
    if (
        file_sha256(diagnostic)
        != load_json(ART / "diagnostic_design.json")["source_sha256"]
    ):
        raise AssertionError("state diagnostic source changed")
    sources[str(diagnostic)] = file_sha256(diagnostic)
    tests = {}
    for name in ("tests_delivery.xml", "tests_inherited.xml"):
        suites = ElementTree.parse(ART / name).getroot().findall(".//testsuite")
        tests[name] = {
            key: sum(int(s.get(key, 0)) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
        if tests[name]["failures"] or tests[name]["errors"]:
            raise AssertionError("test failure")
    if not all(
        not r["mismatches"]
        for r in load_json(ART / "historical_integrity.json")["reports"]
    ):
        raise AssertionError("historical manifest changed")
    result = {
        "sources_checked": len(sources),
        "tests": tests,
        "reserved_cohort_opened": False,
    }
    if delivery:
        status = load_json(ART / "learning/status.json")
        ledger = load_json(ART / "learning/fit_ledger.json")
        if any(v["status"] == "STARTED" for v in ledger["fits"].values()):
            raise RuntimeError("fits still running; no final delivery manifest")
        archive_path = ART / "frozen_sources.tar.gz"
        if not archive_path.exists():
            project = ROOT.parents[3]
            with tarfile.open(archive_path, "x:gz") as archive:
                for name in sorted(sources):
                    path = Path(name)
                    archive.add(
                        path, arcname=str(path.relative_to(project)), recursive=False
                    )
        result.update(
            status=status,
            new_fits=len(ledger["fits"]),
            cumulative_fits=207 + len(ledger["fits"]),
        )
        files = {
            str(p.relative_to(ROOT)): file_sha256(p)
            for p in sorted(ROOT.rglob("*"))
            if p.is_file()
            and p.name
            not in ("delivery_manifest.json", ".pipeline.lock", ".ledger.lock", ".lock")
            and ".pytest_cache" not in p.parts
            and "__pycache__" not in p.parts
            and not p.name.endswith(".tmp")
        }
        save_json(ART / "delivery_manifest.json", {**result, "files": files})
        result["delivery_files"] = len(files)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", action="store_true")
    print(json.dumps(run(parser.parse_args().delivery)))
