# Enmienda técnica 001 — contexto de la sonda confirmatoria

Fecha: 2026-08-20. Se declara después de completar las 1260 vidas y antes de ejecutar el análisis.

La primera ejecución de `pruning_probe` dejó en cero las nueve features dinámicas que la sonda no
manipula. En particular, `novelty=0` está fuera del soporte congelado `[0.5, 0.75]`; por contrato la
política respondió NOOP/OOD en 48/48 casos antes de consultar el calibrador. El banco dirigido de
descubrimiento sí usó la mediana congelada de esas features. Es una inconsistencia de medición.

Corrección única: usar la mediana de las primeras 11 features del dataset de descubrimiento
congelado, reemplazando sólo `age_fraction`, `parameter_pressure`, `compute_pressure` y
`redundancy` por los valores propios de cada sonda. Se conservan seeds 47701–47712, anchuras
128/512, ramas, datos, controlador, umbral, LCB, transacción y criterios preregistrados.

La sonda original se preserva como `pruning_probe_pre_amendment.json`. No se reejecuta ni inspecciona
ninguna vida confirmatoria y no se modifica ningún archivo seguido por el freeze de preregistro.

