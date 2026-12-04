# Gate G2 — aprobado experimentalmente

G2 queda **aprobado** el 19-08-2026 como gate de estabilidad del organismo individual. No es una
declaración de superioridad algorítmica ni habilita por sí solo afirmaciones evolutivas de Phase 4.

| # | Requisito | Evidencia |
|---:|---|---|
| 1 | Sin transiciones vitales inválidas | Máquina cerrada + 69 pruebas Phase 3 |
| 2 | No podar `IMMATURE` o protegido | Homeostasis, Safety Kernel y pruebas |
| 3 | Dormancia/reactivación exactas | Gate persistente y roundtrip exacto |
| 4 | `DEAD` compacta y limpia AdamW | Control entrenado: 626→82, cobertura exacta |
| 5 | Intervenciones restauran estado | Hash exacto modelo/AdamW/RNG |
| 6 | XAI útil/redundante/nulo | Controles causales + bloque nulo entrenado |
| 7 | Decisiones explicables | Señales, ranking, masks y razones en JSONL |
| 8 | Cooldown/persistencia/histéresis | Verificado y medido en 40 vidas |
| 9 | Sin violaciones Safety Kernel | 0/40 vidas |
| 10 | Poda dañina revierte/reactiva | Rollback Phase 2 + reactivación automática |
| 11 | LR/replay/weighting acotados | Verificado en código, pruebas y trazas |
| 12 | Respuesta del regulador | 10/10 comparaciones direccionales favorables |
| 13 | Checkpoint vital completo | Reconstrucción dinámica y logits exactos |
| 14 | Cinco tareas sin NaN/corrupción | 40/40 vidas completas; 0 no finitos |
| 15 | Parámetros/FLOPs/VRAM/tiempo | Trazas por run y agregado canónico |

## Corte cuantitativo

- Cinco semillas por celda: aprobado.
- Violaciones de presupuesto: `0`.
- Acciones demasiado próximas (`<K_dev`): `0`.
- Oscilación máxima: `0.0` (límite `0.15`).
- Eventos no finitos: `0`.
- Respuesta direccional del regulador: `100%` (límite `80%`).
- Poda de control nulo: delta logits `0.0`, AdamW exacto.
- Peak VRAM primario: `0.0741 GiB`; reserva mínima contractual `8 GiB`.

Fuente máquina-legible: [aggregate.json](../artifacts/p3_pilot_20260819/aggregate.json).

## Límite de la conclusión

El efecto factorial del desarrollo sobre accuracy Synthetic fue `+0.46 pp`, IC95%
`[-0.37,+1.29] pp`: seguro y selectivo, pero no superior de forma concluyente. El regulador sí tuvo
un efecto grande en FMNIST: `+58.97 pp` de validación y `-60.86 pp` de olvido. Phase 4 debe conservar
esta separación entre “gate técnico aprobado” e “hipótesis científica todavía abierta”.
