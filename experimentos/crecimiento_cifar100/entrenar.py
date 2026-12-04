"""Repite la vida adaptativa o las 25 vidas emparejadas de CIFAR-100."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "implementacion"
PROJECT = SOURCE / "phase3_5"
SEEDS = (4101, 4102, 4103, 4104, 4105)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", choices=("una", "completo"))
    parser.add_argument("--dispositivo", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--archivo-cifar", type=Path, help="Copia local del .tar.gz binario oficial")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for phase in ("phase1", "phase2", "phase3", "phase3_5"):
        sys.path.insert(0, str(SOURCE / phase / "src"))
    import torch
    from filelock import FileLock
    from datos import prepare
    from neurodev_phase35.cli.run_multidomain_suite import (
        CONTROL_CONDITIONS, _execute_pair, _key, _load_registry, _registered_run,
    )
    from neurodev_phase35.cli.sealed_multidomain import _evaluate_supervised
    from neurodev_phase35.data.multidomain_sealed import load_sealed_scenario_test

    device = args.dispositivo
    if device == "auto":
        # El protocolo reserva 8 GiB libres además de los tensores del entrenamiento.
        available = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        device = "cuda" if available >= 10 * 1024**3 else "cpu"
        print(f"Dispositivo elegido: {device}", flush=True)
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch no detecta CUDA. Usa --dispositivo cpu o instala PyTorch con CUDA.")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    out = ROOT / "salidas/crecimiento_cifar100" / device
    out.mkdir(parents=True, exist_ok=True)
    registry_path = out / "vidas.json"
    single = args.modo == "una"
    with FileLock(str(out.parent / "datos.lock")):
        manifest = prepare(PROJECT, args.archivo_cifar)
    with FileLock(str(out / "campana.lock")):
        registry = _load_registry(registry_path)
        trajectories = {}
        for seed in (SEEDS[:1] if single else SEEDS):
            _execute_pair(PROJECT, "cifar100", seed, registry_path, registry, resume=True,
                          device=device, runs_dir=out / "vidas", adaptive_only=single)
            adaptive = _registered_run(PROJECT, registry, _key("cifar100", seed, "ADAPTIVE"))
            summary = json.loads((adaptive / "summary.json").read_text())
            growth = [(e["step"], e["target_spec"]["width"]) for e in summary["growth_events"] if e["committed"]]
            trajectories[str(seed)] = dict(ancho_inicial=8, pasos=12000,
                cambios=[dict(paso=step, ancho=width) for step, width in growth])
            print(f"Semilla {seed} · ancho inicial 8 · (paso, ancho) {growth}", flush=True)
        if single:
            print(f"Checkpoint de la vida entrenada: {adaptive / 'final.pt'}")
            return
        # Abrir el examen de esta réplica después de haber terminado todas las parejas.
        paths = [_registered_run(PROJECT, registry, _key("cifar100", seed, condition))
                 for seed in SEEDS for condition in ("ADAPTIVE", *CONTROL_CONDITIONS)]
        x, y, fingerprint = load_sealed_scenario_test(PROJECT, manifest)
        rows = _evaluate_supervised(paths, x, y, 100, torch.device(device))
        result = dict(scenario="cifar100", status="REPLICA_INDEPENDIENTE", seeds=list(SEEDS),
                      test_identity_sha256=fingerprint, rows=rows)
        destination = out / "evaluacion.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(destination)
        from reproducir import generate
        (out / "trayectorias.json").write_text(json.dumps(trajectories, indent=2) + "\n")
        generate(destination, out, compare=True, trajectories=trajectories)


if __name__ == "__main__":
    main()
