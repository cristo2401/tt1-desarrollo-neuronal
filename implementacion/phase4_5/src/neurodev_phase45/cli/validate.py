"""Valida configuración, snapshots, datos y procedencia Phase 4.5 sin entrenar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from neurodev_phase35.data.multidomain import PreparedPartitions
from omegaconf import OmegaConf

from neurodev_phase45.genomes import load_source_genomes
from neurodev_phase45.provenance import build_provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/canonical.yaml"))
    args = parser.parse_args()
    project = args.config.resolve().parents[1]
    config = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(args.config), resolve=True))
    if config.get("schema_version") != "4.5.0":
        raise ValueError("Phase 4.5 requires schema 4.5.0")
    if tuple(config["source_seeds"]) != (4601, 4602, 4603):
        raise ValueError("canonical source lineages changed")
    campaigns = (project / str(config["provenance"]["phase4_campaigns"])).resolve()
    genome_hashes: dict[str, dict[str, str]] = {}
    for seed in config["source_seeds"]:
        source = load_source_genomes(campaigns, int(seed))
        genome_hashes[str(seed)] = {
            condition: source.for_condition(condition).genome_hash
            for condition in config["fashion"]["conditions"]
        }
    data_root = (project / str(config["provenance"]["multidomain_root"])).resolve()
    manifests: dict[str, str] = {}
    for family in config["transfer"]["families"]:
        prepared = PreparedPartitions.load(data_root / str(family) / "manifest.json")
        manifests[str(family)] = prepared.manifest.manifest_hash
    payload = {
        "status": "VALID",
        "training_performed": False,
        "provenance": build_provenance(project, config),
        "genome_hashes": genome_hashes,
        "data_manifest_hashes": manifests,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
