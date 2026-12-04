# Arquitectura de GALAXY.2

## Separación de físicas

GALAXY.2 no usa una entidad ambigua llamada `UpdateIR`.

- El programa estructural R2 transforma un carrier `[B,8,48]` y, en el estrato stateful, puede leer
  y escribir estado explícito entre llamadas. Éste es Gate S.
- `OptimizerUpdateIR` recibe exclusivamente `(w, g, m1, m2, step, hypergene)` y produce
  `(delta, m1_next, m2_next)`. Éste es Gate U.

Una campaña Gate U no puede cambiar la arquitectura; una campaña Gate S usa un optimizador fijado.
El factorial conjunto sólo se abre después de congelar las dos búsquedas independientes.

## Flujo Gate S

`SearchPolicy → ProgramGenome → R2 verify_program → deduplicación SHA → twin evaluator →
promoción → AtlasStore → analysis`

Cada gen se expande a nodos físicos; no existe `CALL` ni macro secreta. La verificación R2 comprueba
tipos, layouts, causalidad, estado y recursos. Los descriptores MAP son funcionales y separados del
mapa pasivo de recursos. Un control `SHA256_TO_BIN` distingue calidad-diversidad real del efecto de
mantener un archivo.

## Flujo Gate U

`UpdateSearchPolicy → UpdateProgram → verify_update_program → custom optimizer →
candidate-vs-AdamW → Update Atlas → analysis`

El intérprete de referencia y el backend ejecutable son implementaciones independientes. El shield
limita el paso relativo, rechaza no-finitos y permite rollback transaccional de parámetro y slots.
La certificación prueba equivalencia, near-misses, CPU, CUDA, checkpoint y rollback antes de buscar.

## Atlas y procedencia

Los programas se guardan por hash de contenido. Los eventos son append-only, tienen hash propio y
enlazan el evento anterior. Las escrituras usan lock de proceso y creación exclusiva; los snapshots
incluyen el lock de dependencia R2. El wheel vendor sólo contiene la superficie core certificada.

## Gate final

`gate.py` une seis comprobaciones: atribución interna S, certificación U, atribución interna U,
replicación externa S, replicación externa U y factorial externo. Ningún analizador parcial puede
autorizar avance. Faltar un archivo cuenta como fallo, no como dato pendiente favorable.
