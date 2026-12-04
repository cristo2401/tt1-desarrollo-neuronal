# Estado de implementación — revisión R1.1

## Implementado y probado técnicamente

- Gate S: seis políticas, DSL genética física ampliada, verificación R2, atlas O(1), promoción y
  twins con paneles comunes.
- Gate U: `OptimizerUpdateIR`, verificador, dos ejecutores, transacción, certificador y buscador.
- Separación irreversible discovery→locked/frozen: ningún resultado locked vuelve a la política.
- Controles estáticos entrenados separados por parámetros y cómputo; un no-match hace fallar la
  superioridad, no se imputa.
- Manifiestos únicos generados desde la preregistración: 288 trabajos Gate S y 144 Gate U.
- Arenas internas, métricas, hashes, análisis jerárquico por linaje y gate final derivado desde
  evidencia cruda inmutable.
- CLI, launchers reanudables por trabajo, aislamiento core-wheel para S/U y technical smoke CPU/CUDA.
- Smoke CUDA R1 superado para estructura, UpdateIR y búsqueda U; 30 pruebas locales superadas.

R1 se pausó antes de completar un solo linaje al detectar que la expresión extraída completa de
equality-saturation podía ocupar >1 GB por programa debido al escape recursivo upstream. R1.1 es una
enmienda exclusivamente de almacenamiento: conserva hash semántico, hash de la expresión, tamaño,
contadores y evidencia de reglas, pero omite la cadena redundante. Los parciales R1 quedaron
preservados y no se mezclan con R1.1.

## Deliberadamente no ejecutado

- campaña discovery Gate S;
- certificación completa CPU/CUDA de `OptimizerUpdateIR`;
- campaña discovery Gate U;
- suites externas Gate S/Gate U;
- factorial estructura×update;
- pruebas humanas selladas post-freeze;
- protocolo confirmatorio.

Por lo tanto todavía no hay resultado científico largo, programa ganador ni evidencia de
superioridad. El estado correcto antes de ejecutar el embudo es `R1_TECHNICALLY_VALIDATED_NOT_RUN`,
no `GATE_PASS`.
