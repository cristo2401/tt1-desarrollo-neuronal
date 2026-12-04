"""Descarga los ocho donantes fijados por el manifiesto histórico de SOL.1."""
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

IMPLEMENTACION = Path(__file__).resolve().parents[2] / "implementacion"
MANIFIESTO = IMPLEMENTACION / "phase5_sol_1/configs/upstream_manifest.json"
PUBLICACION = "https://github.com/cristo2401/tt1-desarrollo-neuronal/releases/download/pesos-sol-5.89-v1"


def sha256(path):
    with path.open("rb") as archivo:
        return file_digest(archivo, "sha256").hexdigest()


def descargar(registro):
    destino = IMPLEMENTACION / registro["path"]
    esperado = registro["sha256"]
    if destino.is_file() and sha256(destino) == esperado:
        print(f"Verificado en disco · {destino.name}", flush=True)
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destino.parent, delete=False) as temporal:
        ruta_temporal = Path(temporal.name)
    try:
        with urlopen(f"{PUBLICACION}/{destino.name}", timeout=90) as origen, ruta_temporal.open("wb") as copia:
            shutil.copyfileobj(origen, copia)
        if sha256(ruta_temporal) != esperado:
            raise ValueError(f"SHA-256 incorrecto para {destino.name}")
        ruta_temporal.replace(destino)
        print(f"Descargado y verificado · {destino.name}", flush=True)
    finally:
        ruta_temporal.unlink(missing_ok=True)


if __name__ == "__main__":
    for donante in json.loads(MANIFIESTO.read_text(encoding="utf-8"))["checkpoints"]:
        descargar(donante)
