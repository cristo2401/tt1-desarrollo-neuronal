"""Reproduce únicamente la sonda con contexto de referencia congelado."""

from pathlib import Path

import numpy as np
from neurodev_phase46.io import canonical_sha256, read_jsonl, write_json
from neurodev_phase475.campaign import load_campaign

project = Path(__file__).resolve().parents[2]
campaign = load_campaign(project)
bundle, frozen = campaign._load_bundle()
transitions = read_jsonl(project / "artifacts" / "discovery" / "transitions.jsonl")
base = np.median(
    np.asarray([row["context"][:11] for row in transitions], dtype=np.float64),
    axis=0,
)
rows = campaign._direct_prune_rows(
    families=("fashion_meta",),
    seeds=[int(value) for value in campaign.config["pruning_probe"]["seeds"]],
    widths=[int(value) for value in campaign.config["pruning_probe"]["widths"]],
    base_context=tuple(float(value) for value in base),
    bundle=bundle,
    execute_policy=True,
)
payload = {
    "schema_version": "4.75.0",
    "status": "COMPLETED_WITH_TECHNICAL_AMENDMENT_001",
    "amendment": "artifacts/amendments/AMENDMENT_001.md",
    "controller_freeze_sha256": frozen["freeze_sha256"],
    "controller_updated": False,
    "rows": rows,
    "rows_sha256": canonical_sha256(rows),
}
write_json(project / "artifacts" / "canonical" / "pruning_probe.json", payload)
print(payload["rows_sha256"])
