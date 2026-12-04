# TT1 — Phase 2: motor transaccional de plasticidad estructural

Phase 2 está implementada, entrenada como piloto y auditada. El motor puede ejecutar `NOOP`,
`WIDEN`, `ADD_BLOCK` y `PRUNE` en un safe step síncrono, migrar AdamW, validar un candidato sobre
un shadow fijo, hacer commit o rollback y continuar el mismo run. `G1` queda aprobado como gate de
ingeniería; el piloto no demuestra que crecer sea mejor que usar desde el inicio una red del mismo
tamaño.

## Resultado principal

- El control `STATIC_SMALL` de Phase 2 reproduce exactamente los 102 valores métricos y los seis
  tensores finales del MLP pequeño de Phase 1.
- `WIDEN 128 -> 160` preserva 100% de las predicciones en todos los pilotos; su delta máximo de
  logits en MLP fue menor o igual a `3.815e-6` en el stress test.
- `ZERO_NEW_MOMENTS` fue la mejor política descriptiva de widening: `88.333% ± 0.202 pp` en tres
  seeds, contra `88.281% ± 0.214 pp` del estático de 160 unidades. La diferencia pareada es sólo
  `+0.052 pp` y no constituye evidencia de superioridad.
- `ADD_BLOCK_ZERO` obtuvo `88.341% ± 0.036 pp`, prácticamente igual al control estático
  casi-isoparamétrico de 167 unidades (`88.370% ± 0.026 pp`).
- Una poda destructiva y un widening aleatorio fueron rechazados; ambos runs terminaron con los
  tensores finales bit a bit iguales al control no mutado.
- Diez ciclos entrenados `WIDEN -> PRUNE` (20 transacciones) dejaron logits, modelo y estado AdamW
  exactamente iguales, con crecimiento de memoria CUDA entre ciclos de `0 bytes`.
- El split `sealed_test` no fue consultado: hay cero filas de métricas de test.

El análisis completo está en [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md), la calibración
float32 en [docs/GPU_NUMERICAL_CALIBRATION.md](docs/GPU_NUMERICAL_CALIBRATION.md) y las 18
condiciones del gate en [docs/P2_GATE.md](docs/P2_GATE.md).

## Qué contiene

- Morfismos Net2Wider para `Linear -> Linear` y `Conv2d -> Conv2d`.
- Bloque residual MLP con última proyección inicializada en cero.
- Poda lógica, compactación física y la inversa exacta `PRUNE_MERGE`.
- IDs persistentes de módulos, unidades y parámetros; versiones y hashes de arquitectura.
- `ParameterMapping` completo y cuatro políticas AdamW: reset, momentos nuevos en cero, copia y
  split de momentos parentales.
- Preflight del hard cap de 1,5 M parámetros antes de construir el candidato.
- Shadow validation con finitud, delta absoluto/relativo, agreement, loss shock y dry optimizer
  step sobre una copia conjunta de modelo/optimizador.
- Checkpoints atómicos antes y después de mutar, RNG completo, lineage de widening y restauración.
- Runner reproducible sobre el mismo Fashion-MNIST, split y seeds de Phase 1.
- Métricas densas Parquet, métricas por step, eventos JSONL append-only, snapshots y resúmenes.

La fuente de decisión sigue siendo `EXTERNAL_FIXED_SCHEDULE`. No hay controlador aprendido,
genotipo, evolución, RL, selección por test ni mutaciones asíncronas.

## Verificación reproducible

La verificación normal no vuelve a entrenar:

```bash
./scripts/verify_phase2.sh

PYTHONPATH=../phase1/src:src mamba run -n ml-repro-pytorch \
  python scripts/audit_training_pilot.py \
  --project-dir . \
  --registry artifacts/p2_pilot_20260819/registry.json \
  --output artifacts/p2_pilot_20260819/audit.json
```

El entrenamiento permanece bloqueado por defecto en YAML y exige dos opt-ins explícitos:

```bash
PYTHONPATH=../phase1/src:src mamba run -n ml-repro-pytorch \
  python -m neurodev_phase2.cli.train \
  --project-dir . \
  --config configs/training/pilot.yaml \
  --override condition=WIDEN_ZERO_NEW_MOMENTS \
  --override runtime.device=cuda \
  --override runtime.training_enabled=true \
  --execute
```

Los runs canónicos están enumerados en
`artifacts/p2_pilot_20260819/registry.json`; el auditor vuelve a cargar todos los checkpoints
finales y los 25 checkpoints posteriores a mutaciones, verifica los hashes/eventos y agrega las
tres semillas.
