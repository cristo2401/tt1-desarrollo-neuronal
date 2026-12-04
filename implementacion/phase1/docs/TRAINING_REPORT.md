# Informe experimental de Phase 1 — 2026-08-19

## Protocolo

Se ejecutaron los cinco baselines canónicos sobre Fashion-MNIST en una RTX 5090 usando el entorno
Mamba `ml-repro-pytorch`. Solo se cambiaron mediante overrides el dispositivo (`cuda`), la
autorización explícita y `pin_memory`; optimizador, learning rate, batch, épocas, arquitectura y
presupuestos permanecieron canónicos. AMP quedó desactivado y el modo determinista activo.

- Standard: 42.000 train, 9.000 validation, 20 épocas, batch 128, 6.580 pasos.
- Continual: cinco pares 5×2, 5 épocas por tarea, sin replay, 1.650 pasos globales.
- Tres familias independientes de semillas por baseline.
- El test oficial `sealed_test` no fue leído por el pipeline experimental.

## Resultados agregados

Los errores son desviaciones estándar muestrales entre tres semillas.

| Baseline standard | Parámetros | Accuracy validación | Loss validación |
|---|---:|---:|---:|
| SUP_STATIC_SMALL | 109.386 | 88,167% ± 0,106 pp | 0,3346 ± 0,0021 |
| SUP_STATIC_LARGE | 535.818 | 89,356% ± 0,236 pp | 0,3054 ± 0,0114 |
| SUP_STATIC_CNN_SEED | 1.199.882 | **91,893% ± 0,326 pp** | **0,2482 ± 0,0016** |

| Baseline continual | Accuracy final media | Forgetting medio |
|---|---:|---:|
| CL_STATIC_NO_REPLAY | 19,937% ± 0,017 pp | 98,870% ± 0,029 pp |
| CL_STATIC_LARGE_NO_REPLAY | 19,963% ± 0,013 pp | 99,069% ± 0,091 pp |

La CNN mejora 2,54 puntos porcentuales sobre el MLP grande y 3,73 puntos sobre el pequeño en la
media de tres semillas. El MLP grande mejora solo 1,19 puntos sobre small pese a usar 4,90 veces
más parámetros. En continual, aumentar capacidad no evita el olvido: la diferencia final es de
solo 0,026 puntos y el forgetting incluso aumenta.

## Coste observado de la semilla canónica

Los tiempos son contadores acumulados de entrenamiento y evaluación, no tiempo de arranque del
proceso. Las validaciones periódicas también están incluidas.

| Baseline | VRAM peak | GPU | Wall | Checkpoint final |
|---|---:|---:|---:|---:|
| SUP_STATIC_SMALL | 66,6 MiB | 5,05 s | 11,61 s | step 6.580 |
| SUP_STATIC_LARGE | 74,6 MiB | 5,31 s | 11,63 s | step 6.580 |
| SUP_STATIC_CNN_SEED | 181,8 MiB | 8,19 s | 14,62 s | step 6.580 |
| CL_STATIC_NO_REPLAY | 66,5 MiB | 1,27 s | 2,85 s | step 1.650 |
| CL_STATIC_LARGE_NO_REPLAY | 74,6 MiB | 1,30 s | 2,91 s | step 1.650 |

## Hallazgos y mejoras aplicadas

1. `evaluate_every_steps` estaba declarado pero no ejecutado. Ahora genera validaciones
   periódicas en los pasos configurados.
2. El trainer no guardaba curvas de entrenamiento. Ahora registra loss, accuracy y balanced
   accuracy por época y emite `TRAINING_EPOCH_COMPLETED`.
3. El último paso no coincidía con el intervalo de checkpoint. Ahora cada `fit` guarda un
   checkpoint final obligatorio; todos los runs auditados terminan en 6.580 o 1.650.
4. Una repetición de la semilla canónica produjo 102 métricas idénticas y tensores bit a bit
   iguales en el checkpoint 6.500.
5. Una prueba con actualizaciones reales confirmó equivalencia exacta entre una trayectoria
   continua y otra reanudada en un límite de época.

No se ajustaron hiperparámetros a partir de estos resultados. El MLP large alcanzó su mejor punto
canónico en el checkpoint 5.500 (89,589%) y terminó en 89,400%; ese pequeño descenso confirma que
los checkpoints periódicos son útiles, pero no justifica tocar el protocolo después de observar
validation.

## Interpretación para las fases siguientes

El control standard confirma que el pipeline aprende y que la CNN semilla es un puente razonable
hacia anatomías estructurales. El control continual es deliberadamente malo: cada nueva pareja
alcanza aproximadamente 99%, mientras las anteriores caen a 0%. Esa matriz es una señal basal
clara para medir futuras mejoras; añadir replay aquí destruiría el significado del control
`NO_REPLAY` y adelantaría mecanismos de fases posteriores.

Los 15 run IDs y las dos corridas de repetición están en
`artifacts/p1_pilot_20260819/registry.json`. `scripts/audit_training_pilot.py` valida de forma
repetible integridad, hashes, splits, finalización y checkpoints.
