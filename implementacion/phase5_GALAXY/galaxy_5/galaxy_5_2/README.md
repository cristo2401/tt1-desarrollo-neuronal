# GALAXY.5.2 Memoria episódica causal

Piloto ejecutado y auditado de capacidad, selección y conservación de programas con memoria. [Plan](PLAN.md), [protocolo](PROTOCOL.md) y [resultados](RESULTS.md).

SET alcanzó 99,99% y cayó a 50% al borrar estado: memoria causal demostrada en esta tarea. GRID alcanzó 71,92%, con siete de dieciséis contextos exitosos; no superó el criterio principal conjunto. Las piezas mejoran +3,86 pp SET y +2,51 pp GRID frente a NOOP en las tareas episódicas originales. La duración del recuerdo y la cobertura espacial siguen abiertas.

32 contextos, 280 candidatos entrenados, 160 continuaciones A→B→C, 682 ajustes y 187 pruebas técnicas distintas aprobadas. Una semilla produjo un menú inviable y se mantuvo como fallo con salida NOOP; ver [enmienda](AMENDMENT_01.md). No se sustituyó ni se borró trabajo anterior.

Para reanudar, usar el entorno existente y ejecutar desde esta carpeta:

```bash
source env.sh
python -m galaxy52.isolation run
```

Los checkpoints están completos y no queda entrenamiento activo. La [revisión 5.2-R2 propuesta](NEXT_STEPS.md) no se ha ejecutado. Esta fase no equivale a memoria general ni cierra Phase 5 completa.
