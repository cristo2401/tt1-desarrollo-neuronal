# Protocolo científico GALAXY.2

Estado del protocolo ejecutable: **PREREGISTERED_R1.1_NOT_RUN** para discovery Gate S;
`OptimizerUpdateIR` tiene certificación preregistrada no ejecutada; Gate U está bloqueado.

## Gate S — estructura forward y estado

Unidad estadística: linaje de búsqueda independiente, nunca candidato individual.

Métodos: enumeración P0, uniform random P0, random mutation walk, aging evolution, MAP-Elites y
MAP descriptor control. Los métodos adaptativos reservan exploración; todas las propuestas registran
probabilidad, ancestro, mutación y motivo de selección.

El embudo ejecuta:

- short para candidatos únicos seguros;
- medium para élites globales, de nicho y muestra aleatoria de rechazados seguros;
- long para élites y auditoría aleatoria;
- frozen sin updates, anchor damage y fresh recovery cuando exista observación real.

Cada evaluación usa twins con checkpoint padre, inicialización, minibatches y RNG iguales. NOOP es
el brazo causal. Hard-invalid nunca se ejecuta. La IPW sólo describe yield/selección del pipeline;
no inventa el efecto individual de candidatos no observados.

La preregistración genera, sin listas duplicadas en shell, 288 trabajos: 12 mecanismos × 4 réplicas
× 6 métodos. Los seeds son propios del mecanismo y comunes entre métodos. El analizador rechaza
duplicados, ausencias, trabajos extra, hashes de configuración distintos y mezcla de snapshots.

La atribución a MAP-Elites exige como mínimo 20 linajes pareados por método y límite inferior del
IC95 > 0 en QD-score contra uniform random, aging evolution y descriptor-control. Aun así queda
`EXTERNAL_PENDING`.

La utilidad exige además mejora frozen sobre NOOP y sobre dos brazos estáticos realmente entrenados:
uno pareado por parámetros y otro por training-compute. Ambos se abren sólo tras congelar el
shortlist. Si no existe match dentro de tolerancia, el linaje falla esa condición.

## Gate U — regla de aprendizaje

Primero debe pasar la certificación completa de `OptimizerUpdateIR`: 100k casos válidos, 100k
inválidos, 25k equivalencias/near-misses, 10k ejecuciones CPU, 512 CUDA, 10k rollback y 1k
checkpoint. Saltar CUDA no certifica el gate.

Después se buscan 144 linajes (24 seeds × 6 métodos) sobre familias ill-conditioned, imbalanced, vision-proxy,
temporal-proxy y text-sparse. AdamW ajustado, SGD, zero/random/shuffled update y reset-slots son
controles. Arquitectura y streams quedan fijos. La atribución de búsqueda usa el mismo criterio de
linajes y controles que Gate S.

## Evidencia externa y factorial

Las suites externas deben congelarse después de implementar pero antes de observar resultados;
requieren al menos dos familias retenidas y 20 linajes independientes. Tests oficiales permanecen
sellados. El factorial 2×2 separará estructura descubierta/reset y update descubierto/AdamW con
matching separado de parámetros y training-MAC.

El gate no confía en banderas declarativas: exige un archivo de análisis crudo content-addressed,
recalcula unicidad, número de familias, matching, catástrofes y efecto medio, y verifica todos los
enlaces criptográficos.

Sólo `evaluate-gate` puede autorizar preparar GALAXY.3. No autoriza afirmaciones confirmatorias ni
superioridad: esas requieren un protocolo confirmatorio nuevo, actualmente sólo template.
