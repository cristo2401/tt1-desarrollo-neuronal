"""Read-only numeric audit; no model fitting or alteration of frozen results."""

from __future__ import annotations

import json

import numpy as np
from galaxy35.models import normalizer
from neurodev_galaxy2.durability import load_json

from .analysis import collect
from .common import ART, put
from .learning import expanded_table, fold_indices


def run():
    pools = collect(load_json(ART / "catalog.json"))
    rows = []
    for enhanced in (False, True):
        x, _, _, _, spans = expanded_table(pools, enhanced)
        if enhanced:
            spans["gradient_probe"] = (x.shape[1] - 22, x.shape[1])
        for fold in range(3):
            train, test = fold_indices(pools, fold)
            ti = [4 * i + j for i in train for j in range(4)]
            vi = [4 * i + j for i in test for j in range(4)]
            center, scale = normalizer(x[ti])
            z = abs((x[vi] - center) / scale)
            constant = np.ptp(x[ti], axis=0) == 0
            bad = np.flatnonzero(constant & (scale != 1))
            biggest = np.argsort(z.max(0))[-5:][::-1]
            rows.append(
                {
                    "enhanced": enhanced,
                    "fold": fold,
                    "constant_features_with_spurious_scale": bad.tolist(),
                    "P_categories_train": sorted(
                        {pools[i]["p_program"]["category"] for i in train}
                    ),
                    "P_categories_test": sorted(
                        {pools[i]["p_program"]["category"] for i in test}
                    ),
                    "largest_normalized_test_features": [
                        {
                            "index": int(j),
                            "field": next(
                                k for k, (a, b) in spans.items() if a <= j < b
                            ),
                            "train_constant": bool(constant[j]),
                            "train_min": float(x[ti, j].min()),
                            "train_max": float(x[ti, j].max()),
                            "center_float32": float(center[j]),
                            "scale_float32": float(scale[j]),
                            "center_float64": float(x[ti, j].astype(np.float64).mean()),
                            "std_float64": float(x[ti, j].astype(np.float64).std()),
                            "max_abs_test_z": float(z[:, j].max()),
                        }
                        for j in biggest
                    ],
                }
            )
    return put(
        ART / "representation_audit.json",
        {"read_only": True, "new_fits": 0, "rows": rows},
    )


if __name__ == "__main__":
    print(json.dumps(run()))
