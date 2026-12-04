"""Crea un ZIP de fuentes autocontenido para Overleaf o intercambio."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
destination = root / "output/latex_inf396.zip"
destination.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or relative.parts[0] in {"build", "tmp", "output", ".git", "final"}:
            continue
        if relative.name in {"entrega_parcial_inf396.pdf", "informe_final_inf396.pdf", "entorno-figuras-linux-64.txt"}:
            continue
        if "__pycache__" in relative.parts:
            continue
        archive.write(path, relative)
print(destination)
