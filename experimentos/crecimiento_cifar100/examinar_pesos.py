"""Evalúa los pesos publicados de la primera semilla en el examen oficial, sin entrenamiento."""
import argparse
import json
import sys
from pathlib import Path

from datos import digest, obtener_binarios

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "implementacion"
WEIGHTS = HERE / "pesos_semilla4101.pt"
EXPECTED = "ac87becd384e6c5b70344bcd1c4e3c49278d9743849ced106b360a7150119fd3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archivo-cifar", type=Path, help="Copia local del archivo oficial.")
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for phase in ("phase1", "phase2", "phase3", "phase3_5"):
        sys.path.insert(0, str(SOURCE / phase / "src"))
    import numpy as np
    import torch
    from filelock import FileLock
    from neurodev_phase35.models.anatomy import ArchitectureSpec, build_model

    if digest(WEIGHTS) != EXPECTED:
        raise ValueError("SHA-256 del checkpoint de inferencia incorrecto.")
    payload = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    weights = payload["pesos"]
    model = build_model(ArchitectureSpec.from_dict(payload["arquitectura"]))
    model.load_state_dict(weights, strict=True)
    model.to(args.dispositivo).eval()
    if args.dispositivo == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    cache = HERE.parents[1] / "salidas/crecimiento_cifar100"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / "datos.lock")):
        dataset = obtener_binarios(SOURCE / "phase3_5", args.archivo_cifar)
    images = np.memmap(dataset / "test.bin", mode="r", dtype=np.uint8, shape=(10000, 3074))
    mean = np.asarray(payload["media_rgb"], dtype=np.float32).reshape(1,3,1,1)
    std = np.asarray(payload["desviacion_rgb"], dtype=np.float32).reshape(1,3,1,1)
    hits = 0
    with torch.inference_mode():
        for start in range(0, len(images), 256):
            rows = images[start:start + 256]
            x = rows[:, 2:].reshape(-1,3,32,32).astype(np.float32) / 255.0
            x = torch.from_numpy(((x - mean) / std).reshape(-1,3072)).to(args.dispositivo)
            hits += int((model(x).argmax(1).cpu().numpy() == rows[:,1]).sum())
    study = json.loads((HERE / "registros.json").read_text())
    row = next(r for r in study["rows"] if r["seed"] == payload["semilla"] and r["condition"] == "ADAPTIVE")
    print(f"Semilla {payload['semilla']}, ancho final {payload['arquitectura']['width']}, "
          f"{hits}/{len(images)} aciertos ({100*hits/len(images):.2f} %).")
    print(f"Referencia histórica para esa misma semilla: {100*row['sealed_test_accuracy']:.2f} %.")


if __name__ == "__main__":
    main()
