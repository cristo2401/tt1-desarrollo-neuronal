# R1.4 R2 Enmienda de la lesión antes del estudio principal

La calibración R1.4 completó 54 entrenamientos de desarrollo y quedó en
`CALIBRATION_FAILED_DO_NOT_RUN_MAIN`. Los 18 padres superaron 85% de precisión en todos los
presupuestos, pero ninguna combinación consiguió daño calificable en al menos 90% de ellos.
La mejor cobertura fue 12/18 con 256 pasos y lesión de 75% del readout; más entrenamiento no
arregló esta limitación. No se ejecutó ningún contexto principal ni se evaluó eficacia de candidatos.

El readout aislado resultó una intervención insuficiente para este receptor aprendido. R2
extiende la misma máscara Bernoulli a cuerpo, normalización y readout del receptor, conservando
el programa fuera del daño. El objetivo es establecer una capacidad adquirida y luego reducirla
de forma medible antes de comparar reparación; no favorecer a un buscador.

Se mantienen los umbrales de 85% de dominio, pérdida mínima de 10 pp, precisión dañada mínima
de 52%, cobertura de desarrollo 90%, presupuestos y fracciones. La calibración utiliza un
namespace nuevo y no mezcla resultados R1.4 con R2. Si vuelve a fallar, no se abre la evaluación
principal. Los programas seleccionados, semillas de evaluación principal y reglas de comparación
se mantienen; sólo cambia el hash de configuración que declara la enmienda.

También se corrigen metadatos operativos: estado final de calibración, relectura idempotente de
una calibración terminada y publicación reanudable del atlas antes del análisis de completitud.
No alteran el entrenamiento. El código inicial y sus freezes permanecen intactos en `revisions/r1_4`
y `artifacts/r1_4_development`; R2 tiene carpetas y freezes nuevos.
