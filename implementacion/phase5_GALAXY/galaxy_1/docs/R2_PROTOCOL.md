# GALAXY.1-R2 — Protocolo de certificación

## Estado y pregunta

Estado inicial: `PREREGISTERED_NOT_RUN`. La campaña es una certificación técnica, no aprendizaje,
búsqueda de arquitecturas ni evaluación de superioridad.

Pregunta: ¿el sustrato físico rechaza programas inválidos, identifica sólo equivalencias exactas,
produce la misma función/gradiente en intérprete y backend, preserva funciones bajo los morfismos
declarados y restaura el organismo exactamente?

## Prohibiciones

- `training_authorized=false`;
- `search_authorized=false`;
- no datasets ni benchmarks de las fases anteriores;
- no tuning con resultados;
- no abrir los programas sellados desde el proceso de búsqueda;
- no afirmar descubrimiento, superioridad, generalización ni causalidad científica.

Los pesos aleatorios utilizados en pruebas diferenciales y morfismos no se optimizan.

## Freeze

`configs/r2_certification.json` fija:

- semilla;
- cantidades exactas de casos;
- SHA-256 del árbol fuente, protocolo y tests;
- SHA-256 de la suite sellada;
- status y prohibiciones.

El propio config y el reporte derivado se excluyen explícitamente del hash para evitar ciclos. El
artefacto final incluye el manifest SHA-256 por archivo. Cualquier cambio del resto del árbol hace
que el runner falle antes de ejecutar.

## Campañas

### 1. Propiedades del IR

- 100.000 programas válidos generados técnicamente deben aceptarse;
- 100.000 inválidos deben rechazarse antes de materializar parámetros;
- 50.000 pares alfa/topológicamente redundantes deben compartir hash canónico;
- 50.000 near-misses conductuales deben conservar hashes distintos;
- 10.000 llamadas macro deben compartir hash físico con su expansión manual;
- los primeros 2.000 pares pasan además por equality saturation acotada y replay de auditoría.

Los generadores sólo crean cadenas técnicas de primitivas, layouts y fallos de contrato. No contienen
plantillas humanas de atención, convolución, residual o memoria.

### 2. Diferencial intérprete/backend

- 2.000 programas físicos distintos;
- 10.000 entradas/gradientes CPU;
- 512 casos CUDA si hay GPU disponible.

El gate exige igualdad bit a bit de la salida y del gradiente de entrada bajo pesos comunes. CUDA se
reporta por separado; si no existe dispositivo, no se inventa un resultado.

### 3. Rollback

10.000 candidatos mutan parámetros y cursores del clon. Cada rechazo debe devolver exactamente el
hash inicial del padre y restaurar RNG.

### 4. Checkpoint

1.000 ciclos save→mutación→load deben restaurar exactamente el hash integral. Los archivos son
temporales, atómicos y no se reutilizan.

### 5. Morfismos

5.000 pares lineales con dimensiones variadas se ensanchan determinísticamente. La salida inicial
debe coincidir dentro de `atol=rtol=2e-6`. Las pruebas unitarias separadas exigen neutralidad bit a
bit para bypass dormante, inserción identidad y extensión cero del estado.

### 6. Expresividad sellada

Cinco pruebas humanas demuestran por expansión P0:

- residual;
- operador local/conv-like 1D;
- operador local/conv-like 2D;
- álgebra de atención;
- transición de memoria recurrente.

Cada una se compara con una fórmula manual independiente. Esto certifica expresividad, no que un
generador haya descubierto esas estructuras.

### 7. Aislamiento

Antes de la campaña, `verify_r2_search_isolation.py` debe probar en `bubblewrap`:

- import del núcleo mínimo;
- ausencia del paquete legado y de las plantillas;
- ausencia física de la suite sellada;
- workspace desmontado;
- red aislada.

## Gates

El status `SUBSTRATE_VALIDATED_NOT_DISCOVERY` requiere simultáneamente:

- cero falsos positivos de validez;
- cero falsos merges exactos observados;
- todos los pares equivalentes canónicos;
- todos los diferenciales disponibles;
- todos los rollbacks y checkpoints exactos;
- todos los morfismos dentro de tolerancia;
- 5/5 pruebas selladas;
- aislamiento cerrado y hashes coincidentes.

Un solo fallo aborta sin publicar un artefacto parcial. La salida usa creación exclusiva y no puede
sobrescribir una campaña anterior.

## Lo que autoriza un resultado positivo

Sólo autoriza diseñar GALAXY.2 sobre este IR y repetir la auditoría cuando cambie la física. No
autoriza buscar libremente, exponer plantillas selladas, afirmar que e-graphs probaron equivalencia
matemática general ni avanzar directamente a Phase 6.
