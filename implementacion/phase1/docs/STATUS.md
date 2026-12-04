# Estado de entrega — 2026-08-19

## Implementado y verificado

- Fundación tipada, Safety Kernel, tres arquitecturas estáticas y única acción estructural `NOOP`.
- Fashion-MNIST con split 42k/9k/9k y test oficial sellado de 10k.
- MNIST, KMNIST, K49, CIFAR-10 y CIFAR-100 descargados, íntegros y reservados para protocolos
  posteriores.
- Eventos append-only, métricas Parquet, manifests, hashes, presupuestos y checkpoints completos.
- Métricas de entrenamiento por época, validación periódica funcional y checkpoint final
  obligatorio.
- Cinco baselines ejecutados con tres semillas independientes en RTX 5090.
- Repetición idéntica con métricas y tensores de checkpoint bit a bit iguales.
- Trayectoria continua y reanudada exactamente equivalentes en la prueba de actualización.
- Ruff aprobado, Mypy estricto aprobado y 38/38 tests aprobados, incluidos dos tests marcados
  `training`.

## Resultado experimental

La CNN obtuvo la mejor validación media: `91,893% ± 0,326 pp`. Los MLP small y large alcanzaron
`88,167% ± 0,106 pp` y `89,356% ± 0,236 pp`. En Split 5×2 sin replay, ambos modelos olvidaron casi
por completo las tareas anteriores: accuracy final media cercana a `19,95%` y forgetting entre
`98,87%` y `99,07%`.

No se usó el test sellado para entrenar, validar, seleccionar checkpoints ni ajustar decisiones.
Los detalles, costes y run IDs están en [TRAINING_REPORT.md](TRAINING_REPORT.md).

## Seguridad por defecto

Los configs canónicos conservan `runtime.training_enabled: false`; ejecutar entrenamiento exige
además `--execute`. La autorización puntual del piloto quedó materializada como overrides dentro
de cada configuración resuelta, por lo que sus hashes difieren de los dry-runs seguros.

## Estado del gate

`P1_FOUNDATION` queda **APROBADO** como fundación experimental reproducible. Esto no abre ni
consume el benchmark final sellado: esa evaluación sigue reservada para el protocolo comparativo
que corresponda y no debe usarse para desarrollar Phase 2.
