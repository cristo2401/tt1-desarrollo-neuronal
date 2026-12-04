"""Tiempos de respuesta síncronos con entrada residente y pico incremental de CUDA."""
import gc
import json
import os
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
from redes import DOSES, OUT, RUNS, from_checkpoint, subset, write


def sync(device):
    if device=="cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def main():
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    design = json.loads((OUT/"seleccion.json").read_text())
    ref,_ = from_checkpoint(RUNS[0])
    levels = design["runs"][RUNS[0]]["paths"]["daño"]
    models = {"original":ref}
    for dose,ix in zip(DOSES[1:],levels[1:],strict=True):
        for mode in ("compacto","ceros"):
            models[f"{mode}_{dose}"] = subset(ref,*ix,masked=mode=="ceros")
    rng = np.random.default_rng(8534000)
    torch.manual_seed(8534001)
    results = []
    for device in ("cpu","cuda"):
        for batch in (1,128):
            x = torch.randn(batch,784,device=device)
            sync(device)
            peaks = {}
            if device=="cuda":
                # Inicializar cuBLAS y sus espacios persistentes antes de fijar la línea base.
                for model in models.values():
                    model.to(device)
                    model(x)
                    sync(device)
                    model.cpu()
                # Los otros modelos permanecen en CPU durante el sondeo de memoria.
                for name, model in models.items():
                    gc.collect()
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    model.to(device)
                    model(x)
                    sync(device)
                    peaks[name] = torch.cuda.max_memory_allocated()-base
                    model.cpu()
                    assert torch.cuda.memory_allocated()==base, (name,base,torch.cuda.memory_allocated())
            for model in models.values():
                model.to(device)
                for _ in range(30):
                    model(x)
                sync(device)
            times = {name:[] for name in models}
            for _ in range(21):
                for name in rng.permutation(list(models)):
                    model = models[name]
                    for _ in range(3):
                        model(x)
                    sync(device)
                    samples = []
                    for _ in range(31):
                        t0 = time.perf_counter_ns()
                        model(x)
                        sync(device)
                        samples.append((time.perf_counter_ns()-t0)/1000.)
                    times[name].append(statistics.median(samples))
            for name,v in times.items():
                results.append(dict(device=device,batch=batch,name=name,peak=peaks.get(name),
                     block_us=v,median_us=statistics.median(v),iqr=np.quantile(v,[.25,.75]).tolist()))
            for model in models.values():
                model.cpu()
    gpu_state = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],text=True).strip()
    cpu = next(line.split(":",1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    write("rendimiento.json",dict(cpu=cpu,core=core,torch=torch.__version__,cuda=torch.version.cuda,gpu=gpu_state,
          platform=platform.platform(),dtype="float32",threads=1,replicas=21,calls_per_block=31,results=results))
    print("44 combinaciones de red, dispositivo y lote medidas.")

if __name__=="__main__":
    main()
