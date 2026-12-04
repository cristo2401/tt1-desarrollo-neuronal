# GALAXY.3.5-R1 — Arranque de memoria y selección informada por error

Esta revisión es desarrollo, no confirmación ni autorización para GALAXY.4. Conserva intactos el piloto y su manifiesto. No abre las cohortes principales de ajuste, calibración o reserva. Se buscan mejoras falsables; no se exige un resultado positivo.

## Preguntas y contrato

1. ¿Una rama inicialmente identidad puede aprender a abrir su gate si prepara estado privado dentro del episodio?
2. ¿Los programas con transporte temporal demostrado usan memoria durante la tarea, y mejora eso la precisión?
3. ¿Gradientes predecisión y una pérdida de ranking permiten seleccionar mejor que tamaño, ridge y muestreo uniforme?

`strict` reproduce el contrato anterior. `private` conserva exactamente la salida y el estado público con gate cero, pero permite estado privado explícito, local al episodio y separado por rama. No se afirma neutralidad del estado interno, consumo nulo ni memoria gratuita. Al abrirse el gate se promueve el estado privado; al terminar el episodio se descartan ambos canales. No hay caché escondida en el módulo. El checkpoint conserva la política; los de entrenamiento se escriben en límites de episodio, con AdamW, RNG y cursor completos. Checkpoints de inferencia deben incluir ambos canales.

El ejemplo humano WRITE_STATE→ADD_STATE es sólo una prueba técnica sellada, no se implanta en el catálogo. Su éxito prueba posibilidad de arranque, no utilidad general ni descubrimiento autónomo de memoria.

## Catálogo fijado sin resultados

18 bloques independientes, seis por layout SET/SEQUENCE/GRID, cinco raíces nuevas por bloque: P y cuatro Q. Se excluyen hashes y firmas estructurales conocidas. Tres bloques por layout tienen tamaños variados; los otros tres igualan parámetros residentes de las cuatro Q a 0, 768 y 1536. No se presume igualdad de MAC o latencia.

P alterna sin estado, lectura sin escritura y transporte temporal. Las cuatro Q contienen una sin estado, una de lectura y dos temporales; su orden se permuta antes de medir resultados. La generación es aleatoria tipada, no se entregan motivos humanos. Para transporte temporal se exige escritura y cambio RMS ≥1e-4 al resetear y al permutar el estado entre llamadas, con dos inicializaciones fijas. Los controles de lectura deben ser sensibles al estado inyectado pero no escribirlo. Se registran rechazo, masa de propuesta y desconocimiento de la propensión condicional tras filtros. Estos filtros son de capacidad mecánica, no de calidad en tareas.

## Diseño factorial y presupuesto

Dos mecanismos por layout, los mismos del piloto; cuatro streams nuevos, dos inicializaciones, dos sitios y dos políticas de estado. Total: 1152 pools, 90 raíces, 18 unidades de catálogo. Las políticas comparten padre, inicialización, stream, minibatches y presupuesto. Los 96 padres aprenden A durante 256 actualizaciones y deben superar 85% de cualificación; si falla uno se detiene sin sustituirlo selectivamente.

Cada pool contiene NOOP, P, cuatro Q, cuatro P+Q y controles estáticos de parámetros/MAC de la implementación certificada, deduplicados cuando son idénticos. Adaptación B: 256 actualizaciones, mediciones 64/256, checkpoint cada 16, episodios indivisibles. Presupuesto máximo de sesión de recolección: dos horas; almacenamiento adicional máximo 30 GiB; 12 workers CPU como máximo, 12 GiB RAM y 6 GiB VRAM de reserva. Una comparación técnica CPU/CUDA usa sólo tiempos y memoria, nunca precisión, para justificar el backend. Las redes minúsculas pueden ser más rápidas en CPU; el evaluador neuronal se entrena en la 5090.

Se conserva todo fracaso numérico: consume el presupuesto, no se reemplaza ni se elimina silenciosamente. Un agotamiento de recursos pausa con checkpoints; no se amplía automáticamente el presupuesto. Los resultados nuevos no se comparan causalmente con el piloto viejo porque cambian catálogo y streams.

## Features y aprendizaje, fijados antes de etiquetas

Se mantienen los descriptores físicos y probes originales. Se añade una bandera de política a todos los modelos y 22 valores: gradientes de los gates respecto de CE en dos mitades de soporte A/B, magnitud/dispersión/concordancia y las pruebas mecánicas del catálogo. Sólo A_qual y B_train; máximo 64 llamadas distintas por rol, reutilizadas para cuatro candidatos y 16 backwards por pool. Cero pasos de optimización y ninguna etiqueta exterior. Se contabilizan coste, RNG y ausencia de mutación del receptor.

Cinco configuraciones únicas, sin barrido:

- `ridge_base`: features originales más política, alpha=10.
- `ridge_gradient`: mismas features y los 22 valores nuevos, alpha=10.
- `attention_gradient_regression`: encoder de grafo y atención con tres refinamientos compartidos, objetivo Huber original.
- `attention_gradient_ranking`: misma arquitectura y Huber, más 0.25 por pérdida logística pairwise sobre el margen B predicho; diferencias ≤0.5 puntos porcentuales no imponen orden.
- `mlp_gradient_ranking`: control MLP con las mismas features y objetivo de ranking.

Tres folds por índice de bloque módulo tres, tres semillas fijadas 3511/3512/3513: 45 fits adicionales, 117 previos, 162 de desarrollo en total. Ridge también cuenta como fit por semilla aunque sea determinista. Entrenamiento sólo en bloques de los otros folds y streams 0/1; evaluación en bloques retenidos y streams 2/3. Inicializaciones, sitios, políticas y todas las Q de una raíz nunca se separan entre train/test. Normalización sólo train. Redes: 120 épocas fijas, AdamW lr=1e-3, wd=1e-4, clip=3, batches de hasta 32 pools completos, orden determinista compartido. No early stopping ni selección por test. Semillas se promedian como ensemble predeclarado, no se elige la mejor. No refits finales ni despliegue automático.

La regla de decisión conserva presupuesto de dos Q más P y selección final sólo por B interno. Tamaño y uniforme usan exactamente la misma regla; uniforme se integra sobre sus 12 órdenes posibles. No se usa A exterior como veto. Se informa precisión B, daño A, interacción, coste y fracasos por separado. El objetivo no exige que las primitivas por sí solas resuelvan retención.

## Diagnóstico y análisis

Análisis primario a 256; 64 es trayectoria descriptiva. Contraste privado−estricto apareado, sin confundirlo con la mejora de catálogo. Informar global, por layout, episodicidad y pools de tamaño igualado/mixto. Bootstrap agrupado por bloque y stream compartido, agregando init/sitio/política; nunca tratar miles de brazos como réplicas independientes. Sólo tres bloques por layout en cada estrato de tamaño: intervalos descriptivos, no garantías confirmatorias.

En los 18 bloques se fija un panel sin seleccionar ganadores: primer Q temporal, stream 2, init 0, PRE_BODY, mecanismo episódico, ambas políticas (36 P+Q). Medir segunda llamada natural, estado reseteado y estado permutado; precisión, RMS de logits, gates, bytes públicos/privados y escrituras por separado. Una caída causal al borrar estado no implica que ese estado sea útil; se contrasta con precisión natural y controles. No se repite aquí retorno a A ni se afirma conservación superior: esa evidencia exige un diseño posterior específico.

## Salida y criterios

Entregar tests técnicos, datos reproducibles, comparaciones OOF, cobertura y límites. Una mejora del evaluador requiere superar uniformidad y tamaño en bloques/streams retenidos, especialmente al igualar parámetros; una sola media positiva no basta. Si sólo mejora ridge, se prefiere el método más simple. Si nada mejora, se conserva el resultado y no se continúa buscando hasta encontrar un ganador. Cualquier cambio tras congelar este protocolo requiere otra revisión explícita y nuevo presupuesto.
