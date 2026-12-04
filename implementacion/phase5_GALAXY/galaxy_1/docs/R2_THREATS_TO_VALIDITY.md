# GALAXY.1-R2 — Amenazas a la validez

## Alcance de la certificación

R2 prueba consistencia de implementación bajo una gramática acotada. No prueba que los programas
sean útiles, aprendibles, eficientes en hardware real ni superiores a mecanismos humanos.

## Equivalencia incompleta

La canonicalización y el e-graph reconocen un subconjunto deliberadamente conservador. Dos
programas semánticamente iguales pueden quedar separados. Es preferible un falso negativo de
deduplicación a fusionar programas flotantes no equivalentes. No se aplican asociatividad,
conmutatividad o distributividad flotantes. El motor es una referencia Python inspirada en
equality saturation; no es una reimplementación completa de `egg`.

## Cobertura finita

Las campañas grandes siguen siendo muestras finitas y sus generadores son técnicos. Cero fallos en
100.000 casos no demuestra ausencia universal de errores. Pruebas unitarias adversariales y schemas
fail-closed reducen, pero no eliminan, esta amenaza.

## Oráculos relacionados

El intérprete y el backend comparten el IR y el typechecker, aunque sus ejecuciones se implementan
por caminos distintos. Un error común en la especificación podría sobrevivir a la prueba diferencial.
Las cinco fórmulas manuales selladas son un tercer oráculo limitado.

## MAC y memoria

La contabilidad es analítica: MAC, bytes de estado y pico de activaciones bajo liveness. No equivale
a FLOPs físicos, latencia, energía, kernels fusionados ni memoria real del autograd. Es adecuada para
gates estáticos reproducibles; GALAXY.2 deberá añadir profiling descriptivo sin sustituir los counts.

## Neutralidad inicial

`DORMANT` es un bypass bit a bit. El ensanchamiento lineal es numéricamente preservante dentro de
tolerancia porque las operaciones flotantes cambian de orden. Una compuerta cero puede retrasar el
gradiente de módulos aguas arriba. Las pruebas verifican liveness, pero no velocidad de aprendizaje.

## Estado y causalidad

La causalidad se hace cumplir en el IR para `SEQUENCE` y en shifts. Esto no demuestra causalidad de
un pipeline externo que construya mal sus entradas. El estado es explícito y staged dentro de una
ejecución; sistemas distribuidos o escrituras concurrentes quedan fuera de R2.

## Checkpoint

La restauración exacta se valida en la misma versión de PyTorch y contrato de backend. Portabilidad
entre versiones, arquitecturas CUDA, sistemas de archivos o procesos distribuidos no está certificada.
Los generadores nombrados y cursores deben representar fielmente al sampler futuro; si GALAXY.2 añade
un sampler con estado adicional deberá registrarlo como componente.

## Aislamiento

`bubblewrap` demuestra aislamiento en este host Linux y con este launcher. No impide que un futuro
runner diferente vuelva a montar el workspace. Por eso la auditoría de aislamiento es un preflight
obligatorio, no una afirmación permanente.

## Suite humana sellada

La suite contiene cinco mecanismos y fue escrita por humanos. Puede probar expresividad de esos
casos, pero no exhaustividad. Su presencia en el mismo repositorio no es fuga mientras el proceso
de búsqueda use el wheel mínimo y el sandbox auditado; una ejecución fuera de esa frontera queda
contaminada por definición.

## Separación de fases

GALAXY.1-R2 no contiene generador, reward, RL, dataset ni selección por desempeño. Las futuras
afirmaciones sobre descubrimiento deben provenir de nuevas ejecuciones preregistradas en GALAXY.2,
con programas sellados retenidos y controles igualados por parámetros, MAC e interacciones.

