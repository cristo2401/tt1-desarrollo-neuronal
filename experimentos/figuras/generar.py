"""Genera las figuras y tablas de la galería desde los registros incluidos en el clon."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cifar100
import matplotlib.pyplot as plt
import organismo
from estilo import ROOT, TINTA
from matplotlib.backends.backend_pdf import PdfPages


def generar(output):
    output.mkdir(parents=True, exist_ok=True)
    # Publicar los archivos sólo después de calcular y validar todas las figuras.
    with (
        TemporaryDirectory(dir=output) as folder,
        plt.rc_context(
            {
                "font.family": "DejaVu Sans",
                "font.size": 10.5,
                "axes.labelcolor": TINTA,
                "axes.labelsize": 11,
                "text.color": TINTA,
                "pdf.fonttype": 42,
                "savefig.facecolor": "white",
            }
        ),
    ):
        stage = Path(folder)
        pages = (
            ("cifar100_arquitecturas", lambda: cifar100.arquitecturas(stage)),
            ("cifar100_crecimiento", cifar100.curvas),
            ("cifar100_aporte_bloques", lambda: cifar100.aporte(stage)),
            ("cifar100_familias", lambda: cifar100.clases(stage)),
            ("poda", organismo.poda),
            ("reactivacion", organismo.archivo),
            ("herencia", organismo.herencia),
            ("aprendizaje_continuo", organismo.continuo),
            ("vida_en_la_arena", organismo.vida),
        )
        meta = {
            "Title": "Desarrollo neuronal · Galería de resultados",
            "CreationDate": None,
            "ModDate": None,
        }
        with PdfPages(stage / "figuras.pdf", metadata=meta) as pdf:
            for name, draw in pages:
                fig = draw()
                try:
                    fig.savefig(stage / f"{name}.png", dpi=160)
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
        for artifact in sorted(stage.iterdir()):
            artifact.replace(output / artifact.name)
    print(f"9 figuras, 3 tablas CSV y el PDF en {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=ROOT / "salidas/galeria")
    generar(parser.parse_args().salida)
