# Gate `P1_FOUNDATION` — APROBADO

| Requisito | Evidencia | Estado |
|---|---|---|
| small/large usan el mismo pipeline | tres semillas por arquitectura, misma CLI y split | aprobado |
| hashes deterministas | arquitectura/dataset/split/config en cada manifest | aprobado |
| repetición exacta | 102 métricas y tensores del checkpoint 6.500 idénticos | aprobado |
| checkpoint final | paso 6.580 standard y 1.650 continual en las 15 corridas | aprobado |
| resume determinista | trayectoria continua/reanudada con tensores finales exactos | aprobado |
| eventos cronológicos | 15 runs terminan en `RUN_FINISHED`, sin `RUN_FAILED` | aprobado |
| matriz continual completa | 15 celdas por corrida, tres semillas por tamaño | aprobado |
| recursos reales | VRAM, GPU-seconds, wall time, muestras y FLOPs en Parquet | aprobado |
| Safety Kernel | límites activos y ninguna violación en el piloto | aprobado |
| test sellado protegido | cero filas métricas `sealed_test`; solo train/validation | aprobado |
| no existe mutación | acciones permitidas y ejecutadas limitadas a `NOOP` | aprobado |
| datos complementarios íntegros | manifiesto de MNIST/KMNIST/K49/CIFAR-10/100 | aprobado |

La aprobación cubre la fundación reproducible y sus controles estáticos. No convierte el test
oficial en validación de desarrollo ni autoriza replay, crecimiento, poda u otros mecanismos de
fases posteriores.

Registro auditable: `artifacts/p1_pilot_20260819/registry.json`. Auditor:
`scripts/audit_training_pilot.py`.
