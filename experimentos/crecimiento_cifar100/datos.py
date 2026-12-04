"""Adquiere únicamente CIFAR-100 binario y reproduce la partición original."""
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz"
ARCHIVE_HASH = "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec"
BINARY_HASHES = {
    "train.bin": "f31298fc616915fa142368359df1c4ca2ae984d6915ca468b998a5ec6aeebf29",
    "test.bin": "d8b1e6b7b3bee4020055f0699b111f60b1af1e262aeb93a0b659061746f8224a",
}
SPLIT_SEED = 20260820


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def obtener_binarios(project, local_archive=None):
    root = project.parent / "phase1/data/cifar100"
    root.mkdir(parents=True, exist_ok=True)
    target = root / "extracted/cifar-100-binary"
    if not all((target / name).is_file() and digest(target / name) == checksum
               for name, checksum in BINARY_HASHES.items()):
        with tempfile.TemporaryDirectory(dir=root) as folder:
            stage = Path(folder)
            archive = local_archive or stage / "cifar-100-binary.tar.gz"
            if local_archive is None:
                print("Descargando CIFAR-100 de la Universidad de Toronto…", flush=True)
                with urlopen(URL, timeout=120) as source, archive.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
            if digest(archive) != ARCHIVE_HASH:
                raise ValueError("El archivo descargado no coincide con CIFAR-100 binario.")
            with tarfile.open(archive, "r:gz") as bundle:
                for name, checksum in BINARY_HASHES.items():
                    member = bundle.getmember(f"cifar-100-binary/{name}")
                    if not member.isfile():
                        raise ValueError(f"Entrada inválida en CIFAR-100: {name}")
                    with bundle.extractfile(member) as source, (stage / name).open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    if digest(stage / name) != checksum:
                        raise ValueError(f"SHA-256 inválido para {name}")
            target.mkdir(parents=True, exist_ok=True)
            for name in BINARY_HASHES:
                (stage / name).replace(target / name)
    return target


def prepare(project, local_archive=None):
    from neurodev_phase35.data.multidomain import MultidomainManifest, prepare_scenario

    obtener_binarios(project, local_archive)
    path = project / "data_multidomain/cifar100/manifest.json"
    if not path.exists():
        path = prepare_scenario(project, "cifar100", seed=SPLIT_SEED)
    manifest = MultidomainManifest.load(path)
    if (manifest.scenario != "cifar100" or manifest.seed != SPLIT_SEED
            or manifest.source_train_sha256.get("train.bin") != BINARY_HASHES["train.bin"]):
        raise ValueError("Los datos preparados no corresponden a la partición del experimento.")
    return path
