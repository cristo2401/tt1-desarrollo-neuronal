# GALAXY.3 R3 Base de compatibilidad revisada

Esta revisión corrige el contrato de consulta y audita el cumplimiento del plan original.
**No es GALAXY.3.5, no reentrena modelos y no promueve automáticamente una versión.**
El [informe de revisión](./REVIEW.md) describe hallazgos, pruebas y pendientes científicos.
El [estado vigente de GALAXY.3](../../CURRENT.md) distingue esta entrega de las campañas históricas.

## Componentes disponibles

- `CompatibilityService(version="v1" | "r1")`: consulta con validación dura, soporte anterior a
  decidir, salidas con disponibilidad explícita y alarmas empíricas de contexto desconocido.
- `compare_programs`: distingue identidad canónica de programa, firma estructural y posibilidad
  de fusionar instancias. Esta última nunca se autoriza sólo por compartir programa o embedding.
- `FunctionalIndex`: vecinos sobre descriptores estructurales y funcionales normalizados con
  desarrollo; conserva ocurrencias distintas incluso si su distancia es cero. No aprende atención.
- `grouped_radius`: cuantil por grupos que no fabrica radios finitos con soporte insuficiente.
- Auditoría común de V1/R1 congelados y siete modelos OOF de R2, con la esperanza exacta de uniforme.

R2 no expone un modelo definitivo: sus modelos son de validación cruzada. Intentar servirlo
como si hubiera sido promovido produce un error. Elegir V1 o R1 debe ser explícito; R3 no
declara ganadora a R1 por tener la mayor media en una auditoría posterior.

## Uso

Todo usa el entorno Mamba existente `ml-repro-pytorch`, sin instalar dependencias:

```bash
./check.sh
./env.sh -m galaxy3r3.benchmark
./env.sh -m galaxy3r3.audit verify
```

Ejemplo dentro de ese entorno, con objetos del carrier y paneles originales:

```python
from galaxy3r3.service import CompatibilityService

evaluator = CompatibilityService(version="v1")
result = evaluator.query(
    description, parent,
    {"a_qual": panels["a_qual"], "b_train": panels["b_train"]},
    piece_seed=42,
    resource_limits={"resident_parameters": 20_000},
    profile="acquisition",
)
```

`description` debe contener el genoma, hash certificado, ancho y lugar de inserción concordantes.
Se admiten exclusivamente carriers CPU float32 8×48 con A aprendida, 16 PRE_BODY o 32 POST_BODY,
una pieza y el régimen fijo AdamW/256 pasos. No se extrapola a otros presupuestos sólo porque
la función pueda recibirlos. Paneles finales, receptores modificados y recursos no finitos se
rechazan. Una respuesta favorable sólo propone una prueba en sombra; nunca ejecuta parches.

La consulta no modifica pesos, buffers, gradientes, modos de entrenamiento ni RNG del receptor,
tampoco cuando falla un probe. La cualificación usa el panel A de diagnóstico; las características
predictivas usan los primeros 64 ejemplos A/B. Los mecanismos/tipos de panel sólo validan el
contrato; sus nombres no entran como características del predictor.

## Incertidumbre y salidas

Los pesos y radios históricos permanecen intactos. La geometría de soporte revisada excluye
`d_*`, separa novedades en características constantes y recalcula el umbral continuo con las
características de calibración históricas. No usa resultados reservados para fijar ese umbral.
Los intervalos son marginales históricos: no garantizan cobertura OOD ni seguridad entre
decisiones seleccionadas. La alarma de novedad tampoco demuestra detectar todo cambio de tarea.

La consulta de adquisición no devuelve reparación como si conociera una lesión real: esa cabeza
queda no disponible. Los diagnósticos episódicos sólo se ofrecen cuando hay tarea episódica y
estado; siguen sin intervalo cuando no existe calibración suficiente. `None` no equivale a cero.
Una interfaz específica para receptores realmente lesionados queda pendiente de validación.

## Integridad

`artifacts/freeze.json` fija código, pruebas y protocolo de esta auditoría. Los manifiestos
históricos de V1/R1/R2 se verifican sin modificarlos. `artifacts/predictions.json` y
`artifacts/choices.json` conservan las decisiones usadas en la comparación; su carácter
retrospectivo está explícito. Repetir el benchmark sólo acepta resultados idénticos.

La entrega incluye **168 pruebas aprobadas**, 35 de esta revisión y 133 anteriores.
No hay entrenamiento pendiente, autoarranque ni cambios en servicios GPU.
