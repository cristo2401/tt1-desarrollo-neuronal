"""Coste de una vida individual y predicción por lotes desde observaciones públicas reales."""
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import torch

from banks80 import BANKS, DEVELOPMENT, grid_game, grid_inputs, view
from base72 import digest
from birth80 import OUT, Child
from design_r2 import read_group
from learner71 import COMPASS, distribution
from pilot80 import folder, initial, paths, simulate_block


def solo():
    rows = {}
    for bank in BANKS:
        arms = ("fundador",)
        # Identidad y mundos de integridad permiten cotejar con la versión vectorizada.
        children = initial(DEVELOPMENT, 0, bank, arms)
        checkpoints = []
        cpu = time.process_time()
        wall = time.perf_counter()
        for b in range(5):
            state, _ = simulate_block(DEVELOPMENT, 0, bank, b, children, arms)
            ref = read_group(paths(folder(DEVELOPMENT, bank, 0), b)[0])["rows"][0]
            row = state["rows"][0]
            assert digest(ref) == digest(row)
            checkpoints.append(row["end"])
        rows[bank] = dict(wall_s=time.perf_counter()-wall, cpu_s=time.process_time()-cpu,
                          checkpoints=checkpoints, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return rows


def accelerator():
    model = Child.rehydrate(read_group(paths(folder(DEVELOPMENT, "morpho", 0), 4)[0])["rows"][0]["checkpoint"])
    batch, cues = grid_inputs(DEVELOPMENT, 0, 0, 0, 0)
    m = view(model, cues[0])
    traces, _, _ = grid_game(batch[0], cues[0], 0, [m])
    example = traces[0]["x"]
    def wall_ms(call, repetitions=40):
        call()
        start = time.perf_counter_ns()
        for _ in range(repetitions):
            call()
        return (time.perf_counter_ns() - start) * 1e-6 / repetitions
    try:
        identity = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                                            "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        identity = None
    report = dict(cpu=platform.machine(), threads=os.cpu_count(), gpu=identity, torch=torch.__version__,
                  cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                  ram_gib=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")/2**30,
                  gpu_usage="sólo perfil", batches=[])
    torch.set_num_threads(1)
    for n in (4, 64, 1024, 8192):
        x = np.tile(example, (1+n//len(example), 1))[:n].copy()
        w = np.tile(np.asarray(m["weights"][0])[None], (n, 1, 1))
        def numpy_model():
            return distribution(np.einsum("ni,nij->nj", x, w)+x[:, 1, None], COMPASS)
        expected = numpy_model()
        def predict(xt, wt, code):
            return ((torch.bmm(xt[:, None, :], wt).squeeze(1)+xt[:, 1, None]) @ code.T).softmax(-1)
        xs, ws, code = [torch.from_numpy(a) for a in (x, w, COMPASS.copy())]
        cpu_ms = wall_ms(lambda: predict(xs, ws, code))
        row = dict(n=n, numpy_ms=wall_ms(numpy_model), torch_cpu_ms=cpu_ms)
        if report["cuda_available"]:
            torch.cuda.reset_peak_memory_stats()
            xg, wg, cg = (v.cuda() for v in (xs, ws, code))
            actual = predict(xg, wg, cg).cpu().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(5):
                predict(xg, wg, cg)
            start.record()
            for _ in range(80):
                predict(xg, wg, cg)
            stop.record()
            stop.synchronize()
            def roundtrip():
                return predict(xs.cuda(), ws.cuda(), cg).cpu()
            row.update(device_ms=start.elapsed_time(stop)/80, roundtrip_ms=wall_ms(roundtrip),
                       max_error=float(np.abs(actual-expected).max()),
                       peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
        report["batches"].append(row)
    return report
