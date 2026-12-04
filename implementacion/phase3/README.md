# Phase 3 — organismo individual entrenado, estable y auditable

Phase 3 ejecuta el ciclo continuo `diagnóstico → regulación → decisión → homeostasis → transacción
Phase 2 → ciclo vital`. El organismo puede ensancharse, añadir bloques, marcar módulos dormantes,
reactivarlos y compactarlos físicamente, siempre con IDs persistentes, rollback y checkpoints.

## Estado

- Entrada Phase 2: **G1 aprobado**.
- Gate Phase 3: **G2 aprobado experimentalmente** el 19-08-2026.
- Evidencia primaria: 40 vidas (dos suites, factorial 2x2, cinco semillas por celda).
- Seguridad: 69 pruebas Phase 3 + 41 Phase 2, Ruff y Mypy estricto aprobados.
- GPU: RTX 5090; peak primario máximo 0.0741 GiB. vLLM permaneció apagado.

G2 certifica estabilidad, auditabilidad y funcionamiento; no demuestra que el desarrollo adaptativo
sea superior. En Synthetic el efecto medio de desarrollo fue `+0.46 pp`, IC95%
`[-0.37,+1.29] pp`, por lo que no se afirma superioridad. En FMNIST había capacidad ociosa y el
organismo no creció en ninguna semilla, que es el comportamiento homeostático correcto.

El resultado fuerte proviene del regulador fijo: en `FMNIST_SPLIT_5X2` la validación final pasó de
`19.97%` a `78.94%`; efecto pareado `+58.97 pp`, IC95% `[+57.92,+60.01]`. El olvido bajó de
`79.18%` a `18.32%`, una reducción de `60.86 pp`.

## Anatomía y reloj vital

```text
DiagnosticSnapshot cada 50 pasos
        ↓ señales normalizadas + XAI causal
DevelopmentController determinista
        ↓ propuesta y ranking
HomeostasisManager
        ↓ persistencia, histéresis, madurez y cooldown
IndividualSafetyKernel + VRAMContract
        ↓ límites absolutos y reserva de 8 GiB
Phase 2 StructuralEngine
        ↓ shadow validation + commit/rollback
LifecycleRegistry + checkpoint + eventos
```

`K_dev` es la separación mínima entre acciones; con el piloto (`250`) y cooldown (`500`), nunca
puede ocurrir más de una acción por ventana. Esto evita depender de un múltiplo arbitrario del
contador global.

El contrato de VRAM congela niveles de 8/16/22/24 GiB y conserva al menos 8 GiB libres. El preflight
estima activo + candidato + momentos AdamW + shadow antes de autorizar una mutación.

## Evidencia reproducible

- [Reporte canónico](artifacts/p3_pilot_20260819/REPORT.md)
- [Agregado completo](artifacts/p3_pilot_20260819/aggregate.json)
- [CSV de 40 vidas](artifacts/p3_pilot_20260819/runs.csv)
- [Efectos factoriales](artifacts/p3_pilot_20260819/factorial_effects.csv)
- [Gate G2](docs/G2_GATE.md)
- [Reporte científico](docs/TRAINING_REPORT.md)

El estrés subdimensionado creció `2→3→4` unidades y añadió un bloque: 12→62 parámetros, tres
commits y cero rollback. El control nulo entrenó una base, hizo `MATURE→DORMANT→DEAD`, esperó 500
pasos dormante y compactó 626→82 parámetros con delta de logits `0.0` y AdamW exacto.

## Ejecución

```bash
cd implementacion/phase3

# Verificación rápida sin GPU
./scripts/verify_phase3.sh

# Una vida entrenada
mamba run -n ml-repro-pytorch env \
  PYTHONPATH=../phase1/src:../phase2/src:src \
  python -m neurodev_phase3.cli.train \
  --config configs/training/fmnist_trained.yaml --project-dir . --execute

# Estrés de crecimiento
mamba run -n ml-repro-pytorch env \
  PYTHONPATH=../phase1/src:../phase2/src:src \
  python -m neurodev_phase3.cli.train \
  --config configs/training/structural_stress.yaml --project-dir . --execute
```

Fashion-MNIST usa train/validation durante la vida; el test sellado ni siquiera se carga hasta
después del último paso. Cada tarea produce un checkpoint atómico que reconstruye anatomía, pesos,
AdamW, identidades, replay, regulador, controlador, homeostasis y RNG.
