# GALAXY.1-R2 — Arquitectura del sustrato físico

## Propósito

GALAXY.1-R2 define la física computacional sobre la que GALAXY podrá construir mecanismos. No
intenta descubrir todavía convoluciones, atención, memoria ni residuales. Su resultado es más
básico: un programa neural tiene una representación física inequívoca, puede rechazarse antes de
crear parámetros, ejecutarse con dos implementaciones independientes, medirse, transformarse sin
romper la función y restaurarse exactamente.

R2 vive en `neurodev_galaxy1.r2`. GALAXY.1 v1 permanece disponible de forma perezosa y no se usa
como implementación del nuevo contrato.

## Fronteras semánticas

Un programa atraviesa cuatro representaciones que nunca se confunden:

1. **IR fuente:** nombres humanos y llamadas a macros permitidas.
2. **IR físico expandido:** sólo primitivas P0; ninguna macro permanece.
3. **IR canónico:** nodos vivos ordenados topológicamente y renombrados por estructura.
4. **artefacto compilado:** módulo `torch.fx` construido únicamente desde un `VerifiedProgram`.

Cada frontera tiene un SHA-256 distinto. El hash físico responde qué se ejecuta; el hash semántico
del e-graph responde qué expresión exacta fue extraída bajo el ruleset acotado; ninguno reemplaza
al otro.

## ABI y sistema de tipos

La interfaz externa fija es `float32[B,8,48]`. El tipo tensorial conserva:

- `dtype`;
- forma, con `B` como único símbolo;
- ejes semánticos (`BATCH`, `TOKEN`, `CHANNEL`, `QUERY`, `KEY`, etc.);
- layout `SET`, `SEQUENCE` o `GRID`;
- contratos `causal` y `masked`.

No hay broadcasting implícito, casting implícito ni inferencia silenciosa de ejes. `LAYOUT_CAST`
es una reinterpretación tipada limitada al carrier externo, no una operación numérica. Los accesos
a estado y parámetros se declaran en manifests separados.

## Primitivas P0

El IR no contiene `CONV`, `ATTENTION`, `RESIDUAL`, `RESNET`, `LSTM`, `SCAN` ni `QK_SCORE`. Sus
átomos son:

- entrada, parámetro, constante e identidad;
- suma, resta, multiplicación, división segura y `MATMUL`;
- reducciones, exponencial, log seguro y activaciones escalares;
- reshape, permute, squeeze, slice, pad, concat y broadcast explícito;
- shift causal/espacial y select;
- lectura y escritura explícitas de estado;
- `CALL`, que debe expandirse higiénicamente antes de verificación.

Las macros no son nuevas leyes físicas. Son abreviaciones versionadas cuya expansión completa se
audita y debe producir el mismo hash físico que la escritura expandida a mano.

## Verificación y contabilidad

El verificador ejecuta, en orden:

1. validación exacta de schemas, nombres y ABI;
2. expansión higiénica de macros;
3. inferencia preliminar de tipos y efectos;
4. eliminación exclusiva de código muerto no observable;
5. canonicalización con certificado;
6. reinferencia independiente sobre el IR canónico;
7. gate de presupuestos.

El reporte calcula parámetros residentes/entrenables, bytes de parámetros y estado, MAC por ejemplo,
operaciones no-MAC, nodos y pico de activaciones por liveness. Las escrituras de estado son staged:
como máximo una por slot y ejecución. Los nodos con efectos nunca cruzan reglas de igualdad puras.

## Canonicalización y e-graph

La canonicalización alfa/topológica es normativa. Sus únicas reescrituras locales son exactas:
identidad, composición de reshape y composición de permute. El certificado registra cada paso y
puede reproducirse.

Además existe un e-graph tipado, inspirado en equality saturation, con union-find, congruencia,
presupuestos de e-classes/e-nodes/iteraciones y extracción determinista. En R2 su ruleset es
deliberadamente pequeño y exacto. No reordena sumas flotantes, no distribuye multiplicaciones y no
optimiza a través de lecturas/escrituras de estado. No se afirma equivalencia con el rendimiento ni
el ruleset completo de `egg`.

## Dos ejecutores independientes

`ReferenceInterpreter` es la semántica normativa eager. Recibe estado explícito, produce
`output + next_state`, impide escrituras en evaluación congelada y puede auditar hashes de trazas.

El backend baja cada nodo a un módulo independiente y luego usa `torch.fx.symbolic_trace`.
Parámetros sólo se materializan después de verificar el programa. La certificación compara salida y
gradiente de entrada entre ambos ejecutores en CPU y CUDA. La compilación opcional con
`torch.compile` no redefine la semántica.

## Implantación y morfismos

Una rama estructural posee tres estados:

- `DORMANT`: bypass verdadero; la rama no ejecuta, no consume RNG y no escribe estado;
- `SHADOW`: ejecuta para diagnóstico, pero salida y estado quedan aislados;
- `ACTIVE`: aplica una corrección mediante una ganancia `tanh` inicialmente cero.

Los morfismos incluidos son inserción identidad, ensanchamiento determinista de dos capas lineales
adyacentes al estilo Net2Wider, extensión de estado con ceros y nacimiento de rama dormante. Cada
operación emite un recibo con hashes y nivel de exactitud. Neutralidad inicial no significa utilidad
aprendida y no se presenta como evidencia de descubrimiento.

## Transacciones y checkpoint

Toda mutación se prueba sobre un clon double-buffer del organismo completo. `commit` entrega el
candidato; `rollback` devuelve el padre exacto y restaura RNG. Los hashes abarcan modelo,
optimizador, estado, cursores, generadores, auditoría, scheduler, scaler y componentes adicionales.

El checkpoint v2 contiene IR fuente/físico/verificado, certificado de normalización, todos los
componentes anteriores, RNG Python/NumPy/Torch CPU/CUDA, generadores nombrados, manifest del backend
y hashes por componente. La escritura es atómica y no sobrescribe. La carga valida todo antes de
mutar el destino y se revierte si la restauración falla.

## Aislamiento de expresividad

Los programas humanos residual, local-1D, local-2D, atención y memoria recurrente están en
`phase5_GALAXY/galaxy_1_sealed`, fuera del paquete. Un builder produce un wheel que contiene sólo el
nuevo núcleo. Una sonda `bubblewrap` desmonta el workspace, no monta la suite sellada y deshabilita
la red. Esta es la frontera que un buscador futuro debe heredar.

