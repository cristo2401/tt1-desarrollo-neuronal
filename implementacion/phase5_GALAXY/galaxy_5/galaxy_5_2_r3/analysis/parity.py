"""Check the measured CPU/GPU agreement on non-chance TRAIN cases for both layouts."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import init
from design import ROOT, contexts, load_json, path_for
from phenotype import get_parent
from screen import assay


def check(family):
    for q in contexts("TRAIN"):
        if q["layout"] != family:
            continue
        recorded = load_json(path_for("screen", q))
        counts = np.array(recorded["correct"])
        live = np.flatnonzero(counts.mean(axis=1) > .55 * recorded["n"][0])
        if not len(live):
            continue
        index = int(live[0]) // 3
        bank = load_json(path_for("banks", q))
        subset = {"triples": [bank["triples"][index]]}
        out = {d: assay(q, subset, get_parent(q), d) for d in ("cpu", "cuda")}
        cpu, gpu = (np.array(out[d]["correct"]) for d in ("cpu", "cuda"))
        assert np.array_equal(gpu, counts[3*index:3*(index+1)])
        diff = int(np.max(np.abs(cpu - gpu)))
        assert diff <= 2
        np.testing.assert_allclose(out["cpu"]["responses"], out["cuda"]["responses"], atol=2e-4, rtol=2e-4)
        return dict(context=q["id"], triple=index, n=recorded["n"], max_count_difference=diff,
                    cpu_correct=cpu.tolist(), gpu_correct=gpu.tolist())
    raise ValueError(f"No informative TRAIN case in {family}")


if __name__ == "__main__":
    init()
    assert torch.cuda.is_available()
    results = {k: check(k) for k in ("SET", "GRID")}
    (ROOT / "technical" / "live_parity.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
