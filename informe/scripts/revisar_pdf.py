"""Comprueba extensión y referencias del PDF compilado, sin paquetes externos."""
from pathlib import Path
import re
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
pdf = root / "output/pdf/entrega_parcial_inf396.pdf"
log = root / "build/main.log"

if not shutil.which("pdfinfo"):
    sys.exit("Falta pdfinfo (Poppler) para verificar la extensión.")
info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
if match is None:
    sys.exit("No se pudo obtener el número de páginas.")
pages = int(match[1])
print(f"Extensión: {pages} páginas; rango de la entrega parcial: 3–5.")
issues = []
if not 3 <= pages <= 5:
    issues.append("El PDF no está dentro del rango de 3–5 páginas.")
if not log.exists():
    issues.append("Falta el registro de compilación build/main.log.")
else:
    content = log.read_text(encoding="utf-8", errors="replace")
    for pattern in (
        r"(?:Citation|Reference) .+? undefined",
        r"There were undefined (?:references|citations)",
        r"Overfull \\[hv]box[^\n]*",
        r"Missing character:[^\n]*",
    ):
        issues.extend(re.findall(pattern, content))
pending = []
for folder in ("config", "componentes", "secciones"):
    for path in sorted((root / folder).rglob("*.tex")):
        if path.name == "comandos.tex":
            continue
        for index, line in enumerate(path.read_text().splitlines(), 1):
            if not line.lstrip().startswith("%") and r"\pendiente{" in line:
                pending.append(f"{path.relative_to(root)}:{index}")
print(f"Pendientes editoriales visibles: {len(pending)}.")
for item in pending:
    print(f"  {item}")
if issues:
    print("Revisar:", *issues, sep="\n  ")
    sys.exit(1)
print("Extensión y referencias comprobadas. La revisión visual del PDF sigue siendo necesaria.")
