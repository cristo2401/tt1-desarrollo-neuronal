"""Infiere las cinco clases más probables con el diccionario entrenado en CIFAR-100."""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "implementacion/phase5_GALAXY/galaxy_5/galaxy_5_2_r2/cifar100_solo_diccionario"
WEIGHTS = HERE / "pesos_cifar100.pt"
EXPECTED = "36331694de49a685e59429dc6d367a5c61cd76f8b4b566c4d5ef0347c3fbf511"


def examinar(model, meta, dispositivo, archivo):
    import numpy as np
    import torch
    from filelock import FileLock
    from inferir_puro import logits_dos_vistas

    sys.path.insert(0, str(HERE.parent / "crecimiento_cifar100"))
    from datos import obtener_binarios

    root = HERE.parents[1]
    cache = root / "salidas/crecimiento_cifar100"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / "datos.lock")):
        folder = obtener_binarios(root / "implementacion/phase3_5", archivo)
    raw = np.memmap(folder / "test.bin", mode="r", dtype=np.uint8, shape=(10000, 3074))
    mean = meta["mu"].to(dispositivo).reshape(1,3,1,1)
    std = meta["sigma"].to(dispositivo).reshape(1,3,1,1)
    hits = [0, 0]
    for start in range(0, len(raw), 256):
        rows = raw[start:start + 256]
        x = torch.from_numpy(rows[:, 2:].copy()).reshape(-1,3,32,32).to(dispositivo)
        normalized = ((x.float() - mean) / std).contiguous(memory_format=torch.channels_last)
        for i, logits in enumerate(logits_dos_vistas(model, normalized)):
            hits[i] += int((logits.argmax(1).cpu().numpy() == rows[:, 1]).sum())
    for name, n in zip(("Una vista", "Imagen y espejo"), hits):
        print(f"{name}: {n}/{len(raw)} ({100*n/len(raw):.2f} %).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--examen", action="store_true", help="Evalúa las 10.000 imágenes oficiales.")
    parser.add_argument("--archivo-cifar", type=Path, help="Con --examen, usa una copia local del archivo oficial.")
    inputs.add_argument("--imagen", type=Path, help="Ruta a una fotografía.")
    inputs.add_argument("--indice-cifar", type=int, choices=range(10000), metavar="0–9999",
                        help="Índice de una imagen del examen oficial descargado al entrenar.")
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.archivo_cifar and not args.examen:
        parser.error("--archivo-cifar se usa junto con --examen.")
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch
    from PIL import Image
    from inferir_puro import cargar, clasificar

    with WEIGHTS.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != EXPECTED:
            raise ValueError("Los pesos no corresponden al checkpoint publicado.")
    if args.dispositivo == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, meta = cargar(WEIGHTS, args.dispositivo)
    print(f"Diccionario visual · {sum(p.numel() for p in model.parameters()):,} parámetros · semilla {meta['seed']}")
    if args.examen:
        examinar(model, meta, args.dispositivo, args.archivo_cifar)
        return
    if args.imagen is not None:
        with Image.open(args.imagen) as source:
            image = source.convert("RGB")
    elif args.indice_cifar is not None:
        binary = HERE.parents[1] / "implementacion/phase1/data/cifar100/extracted/cifar-100-binary/test.bin"
        if not binary.is_file():
            parser.error("Descarga CIFAR-100 mediante el comando de entrenamiento o usa --imagen.")
        with binary.open("rb") as src:
            src.seek(args.indice_cifar * 3074)
            row = src.read(3074)
        image = Image.fromarray(np.frombuffer(row[2:], dtype=np.uint8).reshape(3,32,32).transpose(1,2,0))
        print(f"Imagen oficial {args.indice_cifar}, etiqueta {meta['classes'][row[1]]}")
    else:
        y, x = np.indices((32, 32))
        image = Image.fromarray(np.stack((8*x, 8*y, 128*((x//4 + y//4) % 2)), axis=-1).astype(np.uint8))
        print("Entrada de demostración sintética. Utiliza --imagen para clasificar una fotografía.")
    for pred in clasificar(image, model, meta):
        print(f"{pred['clase']:22} {100*pred['probabilidad']:6.2f} %")


if __name__ == "__main__":
    main()
