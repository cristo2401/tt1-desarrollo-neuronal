# GALAXY.2 R1.3 Operación de la campaña independiente

La ejecución original se conserva detenida tras el fallo numérico del linaje 207. La continuación
usa `artifacts/r1_3_discovery_p1`, `configs/discovery_r1_3_p1.json` y el servicio
`galaxy2-r13-p1-discovery-20261015.service`. Consultar la
[recuperación P1](./R1_3_P1_NUMERICAL_RECOVERY.md) antes de reanudar; los comandos siguientes
describen la ejecución original y no deben usarse para borrar su bloqueo ni mezclar versiones.

La campaña usa el entorno Mamba `ml-repro-pytorch`, doce trabajadores CPU y un presupuesto
fijo de 288 linajes. Después de completar la matriz ejecuta el análisis predefinido, las ablaciones
de estado y los 144 pares contextuales. No inicia GALAXY.3 ni concede un pase automáticamente.

## Estado y archivos

La carpeta de trabajo es `artifacts/r1_3_discovery`. Los archivos principales son:

- `source_freeze.json` y `analysis_freeze.json`: código, configuración y herramientas congelados.
- `live_status.json`: progreso operativo y recursos; los indicadores de presencia no sustituyen la validación.
- `pipeline_status.json`: etapa actual y estado de ejecución, pausa o finalización.
- `runs/*/worker.log`: registro de cada trabajador.
- `operations/*/result.json`: tiempo y muestras de recursos de cada sesión.
- `stationary_analysis.json`: contrastes del análisis, sólo después de completar la matriz.
- `postfreeze/state/summary.json`: ablaciones de los 72 campeones episódicos.
- `postfreeze/contexts/summary.json`: 144 contextos anidados en 48 linajes MAP.

## Reanudar manualmente

Desde la carpeta de GALAXY.2, con la sesión anterior detenida:

```bash
CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:src \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mamba run -n ml-repro-pytorch python tools/discovery_pipeline.py \
  --config configs/discovery_r1_3.json \
  --snapshot artifacts/r1_3_discovery/source_freeze.json \
  --analysis-freeze artifacts/r1_3_discovery/analysis_freeze.json \
  --output artifacts/r1_3_discovery \
  --workers 12 --device cpu --max-seconds 21600
```

La orden no sobrescribe resultados terminados: valida los hashes, protocolo y atlas antes de
omitirlos. Los entrenamientos parciales conservan pesos, optimizador y progreso cada 16 pasos.
La reanudación repite decisiones de búsqueda y trabajo de verificación, pero reutiliza evaluaciones
guardadas. No se garantiza recuperación frente a corrupción física del disco.

La sesión activa se detiene a las seis horas si falta trabajo, conforme a la
[enmienda operativa](./R1_3_OPERATIONAL_AMENDMENT.md). Puede usarse `--max-seconds 7200` para
una sesión manual corta. El código de salida 2 significa pausa,
no un éxito científico. Los fallos tienen código distinto y requieren inspección. Un marcador
`STOP` creado por un fallo impide nuevos despachos; no debe borrarse sin investigar la causa.
La pausa por tiempo no crea ese marcador. No se instala autoarranque al encender el PC.

## Servicio de esta sesión

La ejecución iniciada desde el escritorio puede permanecer activa después de cerrar el panel de
terminal, mediante `galaxy2-r13-discovery-20261015.service`. Se inspecciona y detiene así:

```bash
systemctl --user status galaxy2-r13-discovery-20261015.service
journalctl --user -u galaxy2-r13-discovery-20261015.service -n 40 --no-pager
systemctl --user stop galaxy2-r13-discovery-20261015.service
```

El servicio es temporal, sin reinicio automático. Limita CPU y RAM y deja un margen para el
escritorio. Al apagar el equipo se conservan los checkpoints publicados. vLLM se detuvo, pero
no se desinstaló ni se modificó su configuración de inicio.

## Si termina

`COMPLETE_REQUIRES_SCIENTIFIC_REVIEW` significa que terminaron las etapas previstas, no que se
aprobaron las hipótesis. Se deben interpretar los efectos por familia, controles no factibles,
retención, daño, uso del estado y fracasos. La replicación externa, Gate U, el factorial y las
ablaciones espaciales/de interacciones siguen fuera de esta ejecución.
