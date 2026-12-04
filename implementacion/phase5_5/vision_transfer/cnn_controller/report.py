"""Render the tables from the independently checked per-seed results."""

import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
DATASETS = ("mnist", "cifar10", "cifar100")
DATASET_LABELS = ("MNIST", "CIFAR-10", "CIFAR-100")


def number(n):
    return f"{n:.2f}".replace(".", ",")


def main():
    raw = json.loads((DIR / "summary.json").read_text())
    source = raw["results"]

    def table(conditions):
        output = ["| Condición | MNIST | CIFAR-10 | CIFAR-100 |", "|---|---:|---:|---:|"]
        for title, design, arm in conditions:
            values = [number(source[d][design][arm]["mean"]) + " %" for d in DATASETS]
            output.append("| " + " | ".join([title, *values]) + " |")
        return "\n".join(output)

    def interval(d, key):
        c = raw["contrasts"][d][key]
        return f"{number(c['mean'])} [{number(c['low'])}, {number(c['high'])}]"

    lines = [
        "# Un organismo con visión convolucional y un selector de ramas entrenado en imágenes",
        "Se ajustó la cabeza de elección del controlador original con resultados de organismos que practicaron en Fashion-MNIST, KMNIST y una reserva de CIFAR-10. Para cada arquitectura se midieron 630 alternativas de crecimiento emparejadas y 174 lotes de enrutamiento. El aprendizaje fue supervisado por el efecto de cada acción en imágenes reservadas. El controlador conservó sus demás pesos. En destino, las ramas siguieron entrenándose, las preferencias pudieron cambiar y la política permaneció congelada.",
        "Se compararon cinco semillas por condición y un examen interno de 5.000 imágenes por conjunto. Los exámenes oficiales se mantuvieron reservados. Cada condición de un mismo protocolo vio los mismos ejemplos. La reserva de CIFAR-10 usada para ajustar la política quedó fuera de los 33.000 ejemplos elegibles en el destino. Los índices difieren entre semillas por muestreo y orden, mientras la partición del examen permanece fija. Los ensayos no igualan operaciones de cómputo entre arquitecturas.",
        "## Clasificación con todas las clases desde el comienzo",
        "Todos los tratamientos heredaron experiencia sobre prendas. Dentro de cada semilla, las políticas modulares comenzaron con las mismas ramas y pesos. Después recibieron 1.280 actualizaciones en el destino con clases mezcladas. La CNN residual conserva la salida espacial de la CNN convencional y permite añadir una corrección entrenable antes del clasificador.",
        table(
            [
                ("CNN residual con selección aprendida", "mixed", "visual"),
                ("Mismo organismo con el controlador anterior de secuencias", "mixed", "original"),
                ("Mismo donante, siempre rama residual con compuerta", "mixed", "constant"),
                ("CNN convencional", "mixed", "cnn"),
            ]
        ),
        "## Aprendizaje incremental",
        "Aparecieron cinco grupos sucesivos de clases. Al terminar los 320 pasos hubo que reconocer todas las clases juntas sin conocer el grupo de origen. El primer diseño recibe rasgos de una CNN y los resume a través de un experto. La segunda arquitectura suma el aporte del experto al mapa espacial de la CNN. La CNN convencional utiliza ese mapa directamente.",
        table(
            [
                ("Primer diseño modular, controlador sintético", "original_design", "original"),
                (
                    "Primer diseño modular, controlador ajustado en visión",
                    "original_design",
                    "visual",
                ),
                (
                    "Primer diseño, mantener el tipo elegido en fuentes (atención)",
                    "original_design",
                    "constant",
                ),
                ("Primer diseño, sólo rama densa", "original_design", "fixed"),
                ("Primer diseño, elección aleatoria", "original_design", "random_branch"),
                ("CNN residual, controlador sintético", "residual", "original"),
                ("CNN residual, controlador ajustado en visión", "residual", "visual"),
                (
                    "CNN residual, mantener el tipo elegido en fuentes (residual con compuerta)",
                    "residual",
                    "constant",
                ),
                ("CNN convencional", "original_design", "cnn"),
            ]
        ),
        "### Con experiencia previa en Fashion-MNIST",
        "El donante de cada semilla practicó con prendas durante 320 pasos. Después se conservaron los filtros, los pesos de las ramas, su uso y las preferencias. Se sustituyó el clasificador de prendas por una cabeza nueva. Las filas de selector original y ajustado de cada arquitectura parten del mismo donante. La CNN convencional tuvo las mismas oportunidades de práctica.",
        table(
            [
                ("Primer diseño modular heredado, controlador original", "inherited", "original"),
                ("Primer diseño modular heredado, controlador visual", "inherited", "visual"),
                ("CNN residual heredada, controlador original", "residual", "warm_original"),
                ("CNN residual heredada, controlador visual", "residual", "warm_visual"),
                ("CNN convencional heredada", "inherited", "cnn"),
            ]
        ),
        "La clasificación mezclada y la incremental difieren tanto en el calendario de clases como en el tiempo de entrenamiento. La comparación entre sus porcentajes describe lo que se logró en cada condición.",
        "## Diferencias por pares",
        "Diferencias de acierto en puntos porcentuales, con intervalo t exploratorio del 95 % para cinco semillas y sin ajuste por comparaciones múltiples. Se reutilizó la partición interna de informes previos. La variante residual y la clasificación mezclada se formularon como extensiones exploratorias.",
        "| Contraste | MNIST | CIFAR-10 | CIFAR-100 |\n|---|---:|---:|---:|",
    ]
    for title, key in [
        (
            "Incremental, ajustar el controlador en el primer diseño",
            "original_design.visual minus original_design.original",
        ),
        (
            "Incremental, ajustar el controlador en la CNN residual",
            "residual.visual minus residual.original",
        ),
        (
            "Incremental, CNN residual con selector frente a rama constante",
            "residual.visual minus residual.constant",
        ),
        (
            "Incremental, CNN residual heredada con selector frente a CNN heredada",
            "residual.warm_visual minus inherited.cnn",
        ),
        (
            "Mezclada, CNN residual con selector frente a CNN convencional",
            "mixed.visual minus mixed.cnn",
        ),
        (
            "Mezclada, cambiar el controlador de secuencias por el controlador visual",
            "mixed.visual minus mixed.original",
        ),
        (
            "Mezclada, CNN residual con selector frente a rama constante",
            "mixed.visual minus mixed.constant",
        ),
    ]:
        lines[-1] += "\n| " + " | ".join([title, *[interval(d, key) for d in DATASETS]]) + " |"
    lines.extend(
        [
            "## Ramas y comprobación de los pesos",
            "Número de adiciones del controlador visual entre las 25 decisiones de entrenamiento de cada conjunto (cinco bloques por cinco semillas). Cada decisión restante reutilizó una rama.",
            "| Condición | MNIST | CIFAR-10 | CIFAR-100 |\n|---|---:|---:|---:|",
        ]
    )
    for name, design, arm in [
        ("Incremental, CNN residual nueva", "residual", "visual"),
        ("Incremental, CNN residual heredada", "residual", "warm_visual"),
        ("Mezclada, CNN residual heredada", "mixed", "visual"),
    ]:
        lines[-1] += (
            "\n| "
            + " | ".join([name, *[str(sum(source[d][design][arm]["additions"])) for d in DATASETS]])
            + " |"
        )
    lines.extend(
        [
            "Los quince checkpoints de destino conservados, correspondientes a la semilla 941 fijada por adelantado, reprodujeron el recuento de aciertos de su examen al volver a cargarlos. Como diagnóstico se apagaron las compuertas residuales después de entrenar, manteniendo los mismos pesos y el mismo criterio de selección. El efecto puede variar entre semillas. Los resultados por modelo y la cantidad de etiquetas que cambiaron están en [el resumen numérico](summary.json).",
            "## Usar un organismo entrenado",
            "Los modelos de clasificación habitual están en [mixed](mixed/). Para el aprendizaje incremental con experiencia anterior están en [residual](residual/), con el sufijo `_warm_visual.pt`. Cada archivo contiene la anatomía, los pesos de la CNN y las ramas, las preferencias y la normalización de su conjunto. El cargador verifica el hash del [controlador visual residual](residual/visual_controller.pt) y usa el banco canónico del proyecto para reconstruir la política. El enrutamiento se decide por lote, por lo que su composición puede afectar la ruta.",
            "Desde la raíz del proyecto, para imágenes RGB de CIFAR con tamaño 32×32 o dígitos MNIST de 28×28 (fondo oscuro, dígito claro), el comando devuelve índices de clases. También admite un archivo NumPy uint8 con formato NCHW.",
            "```bash\nmamba run -n ml-repro-pytorch python phase5_5/vision_transfer/cnn_controller/predict.py phase5_5/vision_transfer/cnn_controller/mixed/mnist_visual.pt digito.png\n```",
            "El [protocolo y sus extensiones](PROTOCOL.md) recogen el diseño. Para reproducir el estudio, ejecutar en orden `experiment.py`, `warm.py`, `residual.py`, `mixed.py`, `analyze.py` y `report.py` con el entorno mamba del proyecto.",
        ]
    )
    lines[1:1] = [
        "Con todas las clases presentes y 1.280 actualizaciones, la CNN con ramas heredadas y selector visual alcanzó un acierto cercano al de la CNN convencional. Los tres intervalos pareados de la diferencia frente a esa CNN incluyeron cero. El organismo creó dos ramas entre las 75 decisiones de destino y reutilizó ramas en las otras 73.",
        "En la prueba incremental de 320 pasos, el mismo diseño heredado quedó por debajo de la CNN convencional en los tres conjuntos. En el diseño modular original, ajustar el selector en visión cambió poco el resultado del cuerpo nuevo. Conservar la salida espacial completa permitió clasificar mucho mejor. La ventaja de elegir dinámicamente frente a reutilizar un tipo fijo sigue sin demostrarse bajo estos protocolos.",
    ]
    (DIR / "RESULTS.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
