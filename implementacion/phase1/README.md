# TT1 — Phase 1: fundación reproducible

Esta carpeta implementa `P1_FOUNDATION`: una red fija representada como un organismo
auditable y preparada para extensiones futuras. Phase 1 no contiene crecimiento, poda,
evolución, replay, RL ni lógica social. La única acción estructural permitida es `NOOP`.

## Estado actual

- Núcleo tipado: specs inmutables, estado mutable, eventos append-only e IDs persistentes.
- MLP estáticos small/large y CNN semilla (<1,5 M parámetros) reconstruibles desde
  `ArchitectureSpec`.
- Fashion-MNIST sin dependencia de `torchvision`, split estratificado versionado y vista 5×2.
- Suite local adicional MNIST/KMNIST/K49/CIFAR-10/CIFAR-100 con manifiesto de integridad.
- Safety Kernel con límites de parámetros, VRAM, GPU-seconds y tiempo de pared.
- Eventos JSONL, métricas Parquet, manifest, hashes y layout de corridas.
- Checkpoints periódicos y finales con estados RNG y validación de hashes.
- Trainer/evaluator/continual runner ejecutados y auditados en GPU, pero bloqueados por defecto.
- CLI de entrenamiento segura: exige simultáneamente `training_enabled=true` y `--execute`.
- Pruebas de fundación CPU y pruebas explícitas de actualización/reanudación marcadas `training`.
- Matriz de literatura orientada a decisiones en `research/literature.csv`.

Los seis datasets están descargados y auditados (811 MB). El piloto experimental ejecutó los cinco
baselines con tres semillas en una RTX 5090, sin abrir el test sellado. Resultados y run IDs están
en [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md).

## Entorno Mamba existente

El entorno detectado es `ml-repro-pytorch` (Python 3.12). No se modifica ni se reinstala.
Para trabajar siempre dentro de él:

```bash
mamba run -n ml-repro-pytorch python -V
```

El paquete puede usarse desde el árbol fuente sin instalarlo:

```bash
export PYTHONPATH="$PWD/src"
```

`torchvision` no está instalado; por eso el lector de Fashion-MNIST implementa directamente
el formato IDX oficial. TensorBoard queda deliberadamente fuera de la dependencia base: las
fuentes de verdad son JSONL y Parquet.

## Verificación segura, sin GPU y sin entrenamiento

```bash
./scripts/verify_foundation.sh
```

El script oculta todas las GPU mediante `CUDA_VISIBLE_DEVICES=''`, ejecuta lint y pruebas, y
excluye explícitamente los marcadores `training` y `gpu`.

También se puede validar un plan de experimento sin descargar datos ni entrenar:

```bash
CUDA_VISIBLE_DEVICES='' mamba run -n ml-repro-pytorch \
  env PYTHONPATH=src python -m neurodev.cli.train \
  --config configs/experiment/sup_static_small.yaml
```

Sin `--execute`, el comando solo valida y muestra el plan. Además, todos los configs entregados
tienen `runtime.training_enabled: false`, una segunda barrera contra ejecuciones accidentales.

## Repetir una corrida autorizada

La ejecución real sigue siendo una decisión explícita. Para verificar Fashion-MNIST:

```bash
mamba run -n ml-repro-pytorch \
  env PYTHONPATH=src python scripts/download_fashion_mnist.py --data-dir data/fashion-mnist
```

Los configs canónicos continúan bloqueados. Una corrida reproducible puede habilitarse sin
editarlos mediante overrides, que quedan incluidos en el hash resuelto y el manifest:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src mamba run -n ml-repro-pytorch \
  python -m neurodev.cli.train --project-dir . \
  --config configs/experiment/sup_static_small.yaml \
  --override runtime.device=cuda \
  --override runtime.training_enabled=true \
  --override runtime.pin_memory=true \
  --execute
```

## Contrato de carpetas de una corrida

```text
runs/<run_id>/
├── manifest.json
├── resolved_config.yaml
├── events.jsonl
├── metrics/part-*.parquet
├── architectures/<architecture_hash>.json
├── checkpoints/step_*.pt
└── summary.json
```

La especificación conceptual congelada está en [docs/FORMALIZATION.md](docs/FORMALIZATION.md),
el protocolo reproducible en [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) y el gate en
[docs/P1_GATE.md](docs/P1_GATE.md). Las versiones detectadas del entorno están registradas en
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md), y el corte exacto de esta entrega está en
[docs/STATUS.md](docs/STATUS.md). La comparación detallada con los dos PDF está en
[docs/PDF_ALIGNMENT.md](docs/PDF_ALIGNMENT.md), y las fuentes/roles del banco de datos en
[docs/DATASETS.md](docs/DATASETS.md).
