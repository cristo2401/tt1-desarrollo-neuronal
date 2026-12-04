# Gate G1 — aprobado

`G1` queda aprobado como gate de corrección del motor. Esto significa que crecer, podar y migrar
estado ocurre sin discontinuidad inaceptable y con rollback verificable. No significa que la
plasticidad estructural ya supere a los baselines estáticos.

| # | Condición | Estado | Evidencia |
|---:|---|---|---|
| 1 | `WIDEN_LINEAR` preserva outputs | aprobado | fp64/fp32 y pilotos GPU; agreement 1.0 |
| 2 | `WIDEN_CONV` en CNN pequeña | aprobado | commit 32→40; delta `3.130e-4`, agreement 1.0 |
| 3 | `ADD_BLOCK` casi continuo | aprobado | delta de logits exactamente 0 en shadow |
| 4 | `PRUNE` compacta físicamente | aprobado | shapes, parámetros y optimizer verificados |
| 5 | round trip recupera función | aprobado | logits/modelo/AdamW exactos; 10 ciclos GPU |
| 6 | AdamW conserva estado superviviente | aprobado | mapping y ablación de cuatro políticas |
| 7 | todo parámetro activo está en optimizer | aprobado | cobertura en tests, dry steps y reloads |
| 8 | no queda estado de parámetros eliminados | aprobado | cobertura tras poda y ciclos repetidos |
| 9 | scheduler, AMP, RNG y step sobreviven | aprobado | estado auxiliar y RNG serializados/restaurados |
| 10 | candidato malo no toca al activo | aprobado | poda dañina y widening aleatorio rechazados |
| 11 | rollback permite continuar | aprobado | run termina bit a bit igual al control |
| 12 | checkpoints post-acción recargan | aprobado | 25/25 reconstruidos por el auditor |
| 13 | hashes/eventos reconstruyen secuencia | aprobado | cadenas y snapshots versionados verificados |
| 14 | `SafetyKernel` rechaza exceso pre-allocation | aprobado | test de hard cap y contador de builds |
| 15 | ciclos sin leak sistemático | aprobado | 20 transacciones; delta CUDA entre ciclos 0 B |
| 16 | comparación `STATIC_SMALL/LARGE` | aprobado | tres seeds canónicas de Phase 1 enlazadas |
| 17 | igual límite de parámetros/cómputo | aprobado | controles 160/167, FLOPs, GPU-s y VRAM |
| 18 | decisión sólo externa | aprobado | schedules YAML; sin controlador ni señal de test |

## Criterio oficial

```text
crecer/podar y migrar estado sin discontinuidad inaceptable: APROBADO
```

Artefactos de respaldo:

- `artifacts/p2_pilot_20260819/audit.json`
- `artifacts/p2_pilot_20260819/gpu_cycle_audit.json`
- `artifacts/p2_pilot_20260819/gpu_tolerance_calibration.json`
- `artifacts/p2_pilot_20260819/registry.json`
