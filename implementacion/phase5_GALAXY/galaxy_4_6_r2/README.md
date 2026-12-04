# GALAXY.4.6-R2

Réplica independiente del selector aprendido y prueba controlada de descubrimiento espacial. No abre GALAXY.5.

- [Plan](PLAN.md): preguntas y recorrido.
- [Protocolo](PROTOCOL.md): criterios fijados antes de entrenar.
- [Resultados](RESULTS.md): lectura de la evidencia y límites, una vez terminada la auditoría.
- Código científico en `src/galaxy46r2`; controles y resultados outer en archivos `audit_*`, aislados del buscador.

## Ejecutar y reanudar

Desde esta carpeta, con el entorno Mamba existente (el script resuelve su intérprete):

```bash
bash run.sh technical
bash run.sh freeze   # una sola vez, antes de la campaña
bash resume.sh       # lanzador corregido; también reanuda sin repetir brazos completos
bash run.sh audit
bash run.sh verify
```

`freeze` no debe repetirse con otro timestamp ni cambiarse para eludir un sello. Si se cambia código congelado, se requiere revisión nueva documentada.
La [corrección de montaje](RUNTIME_DEVIATION.md) conserva el sello original y añade un suplemento verificable; usar `resume.sh`, no el lanzador original `run.sh run`.
Cada brazo guarda modelo, optimizador, RNG, programa, identidad de datos y planificación. Una interrupción abrupta puede perder hasta 16 updates del brazo en curso, no los resultados ya comprometidos. Una generación del banco aún no publicada se recalcula determinísticamente al reanudar. Los bloqueos usan `flock` y se liberan al terminar el proceso, incluso tras un apagado: no es necesario borrar archivos `.lock` ni resultados. Si otro proceso conserva el bloqueo, revisar esa ejecución antes de iniciar una segunda.

La fase usa 12 procesos CPU porque la calibración de estos organismos pequeños favorece CPU; no entrena nuevos predictores. Los seis modelos históricos son de solo lectura. vLLM permanece detenido. Los controles CNN/MLP son referencias externas y jamás se ofrecen al generador.

Los artefactos de entrega se sellan al finalizar. Para volver a ejecutar un experimento con cambios, crear una revisión nueva; no modificar los resultados sellados.
