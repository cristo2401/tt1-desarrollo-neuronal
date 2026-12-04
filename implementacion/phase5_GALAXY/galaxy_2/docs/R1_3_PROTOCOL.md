# GALAXY.2 R1.3 Corrección causal y piloto de cobertura

R1.3 sustituye la ejecución de R1.1 y R1.2 después de la auditoría del 15 de octubre de 2026.
El propósito inmediato es disponer de un atlas científicamente interpretable y reanudable,
antes de comprometer varios días de cómputo. El piloto cubre los doce mecanismos y los seis
métodos; no concede un pase de GALAXY.2 ni se incorporará como confirmación posterior.

## Evidencia histórica conservada

La campaña R1.2 se detuvo por autorización del usuario. Sus resultados y eventos permanecen en
`artifacts/gate_s_discovery_r1_2`; el marcador `STOP_AFTER_CURRENT` impide su relanzamiento diario.
La copia `artifacts/pre_r1_3_source_20261015.tar.gz` conserva el código anterior, con SHA256
`aa7f37e667def888baa182463ade84faf1c91f9e35d601a26ca47fef0bc1074c`.

No se mezclan esos resultados con R1.3. El antiguo NOOP dejaba que gradientes de la rama sombra
afectaran al clipping del receptor. Sus contrastes no constituyen una estimación limpia del
beneficio estructural. Los checkpoints incompletos antiguos se conservan como evidencia, pero
no se convierten retrospectivamente en entrenamientos reanudables.

## Cambios del experimento

### Un control causal neutro durante todo el entrenamiento

El NOOP conserva el receptor y su optimizador sin ejecutar una rama sombra con gradientes.
Su trayectoria debe ser exactamente igual con programas de tamaños y operaciones distintos.
La prueba de regresión incluye programas multiplicativos y controles estáticos de distinto ancho.
Se conserva por separado la comparación con controles de parámetros y de MAC: el NOOP funcional
no pretende igualar el trabajo físico de una rama candidata.

La evaluación del mismo NOOP puede reutilizarse cuando coinciden pesos iniciales, datasets,
minibatches, configuración, dispositivo y revisión. Su coste físico se paga una sola vez; los
contadores de ejemplos del resultado describen la trayectoria lógica, no entrenamiento adicional
cada vez que se consulta la caché. No se reutilizan controles con otra semilla o receptor.

### Capacidad representacional de la búsqueda

Se incorporó `SHIFT_Y` para que el buscador pueda distinguir filas y combinar vecindarios en 2D.
La memoria tiene escritura explícita elegible mediante `WRITE_STATE`: ya no se añade automáticamente
la ecuación `tanh(media + estado)` a todos los programas con estado.

Un registro matricial admite producto entre representaciones, normalización y aplicación a valores.
Cada construcción se expande a operaciones R2 y se verifica antes de ejecutarse. No se importan
programas humanos sellados ni se introducen como semillas de búsqueda.

La gramática sigue teniendo sesgos declarados: carrier de ocho tokens de 48 características,
proyecciones factorizadas, una interfaz de estado vectorial con reducción media, y hasta 16 genes.
La normalización matricial es una producción explícita de la gramática, no un descubrimiento
atribuible al buscador. Las interacciones matriciales sin máscara están permitidas en SET y GRID;
no se habilitan en SEQUENCE porque violarían causalidad. R1.3 no certifica descubrimiento de
atención causal general, LSTM arbitraria ni cualquier arquitectura imaginable.

### Mediciones separadas

El descubrimiento estacionario informa precisión final, AUC de adquisición, resultado frozen OOD
y adaptación posterior de la misma familia con conjuntos de entrenamiento y evaluación distintos.
`retention_delta`, `maximum_damage` y `recovery_auc_delta` quedan en `null` cuando no se realizaron
las intervenciones correspondientes. La ausencia de medición no autoriza declarar seguridad.

El campeón se fija por el panel de descubrimiento largo antes de abrir cualquier panel locked.
Los resultados frozen ya no seleccionan el campeón. Las semillas se derivan criptográficamente
de namespace, mecanismo, réplica y función; no mediante desplazamientos aditivos de 10.000.

El descriptor se etiqueta como lo que es: alcance funcional en inicialización aleatoria y proxy
estructural de no linealidad. La cuadrícula es uniforme fija, no una cuadrícula supuestamente
ajustada con un piloto que el código no ejecutó. Las probabilidades de mutación describen la ruta
registrada; no se presentan como probabilidad marginal de un programa canónico.

## Piloto y atlas contextual

La configuración ejecutable es `configs/gate_s_pilot_r1_3.json`:

- 12 mecanismos, 6 métodos y una réplica de búsqueda: 72 linajes diagnósticos.
- Hasta 768 propuestas para obtener 32 candidatos cortos de 16 actualizaciones.
- 8 promociones medias de 64 actualizaciones y 2 réplicas.
- 2 promociones largas de 128 actualizaciones y 2 réplicas, seguidas de paneles locked independientes.
- Auditorías aleatorias de rechazados seguros y controles estáticos del campeón.

El atlas contextual toma, por regla previa, el campeón de MAP-Elites de cada mecanismo, no el
mejor método observado. Lo prueba en tres receptores: ancho 16 con inserción antes del cuerpo,
ancho 16 después del cuerpo y ancho 32 después del cuerpo. Son 36 pares contextuales anidados en
12 linajes, no 36 réplicas independientes de búsqueda.

Cada par usa esta secuencia:

1. Preentrenar el receptor en una tarea A distinta de B.
2. Clonar el mismo receptor y verificar inserción neutral de candidato y NOOP.
3. Entrenar en B con el mismo flujo y presupuesto.
4. Evaluar A y B sin actualizaciones.
5. Reaprender A con entrenamiento separado del panel de evaluación.
6. Comparar el reaprendizaje con un cuerpo fresco de la misma arquitectura y presupuesto de retorno.
7. En otra copia, lesionar un 20% de parámetros del receptor mediante una máscara común y medir
   daño y reparación sin contaminar el brazo de aprendizaje continuo.

Los optimizadores se reinician explícitamente en los límites de etapa, de igual forma en ambos
brazos. Los resultados no prueban todavía modalidades reales con entradas y salidas distintas.

## Rendimiento y recuperación

La implementación mantiene datasets residentes en el dispositivo y sustituye las sincronizaciones
CPU por operación por una comprobación conjunta de todas las banderas de finitud. Se sigue
rechazando un valor intermedio infinito aunque una operación posterior lo convierta en finito.
No se activan precisión reducida ni cambios aproximados de las operaciones.

El benchmark de redes pequeñas favoreció CPU con un hilo por proceso. Se permite hasta 12
trabajadores para reservar capacidad al escritorio. Los procesos CPU ocultan CUDA: en este runtime,
la comprobación de captura del optimizador podía abrir contextos CUDA incluso para tensores CPU.
El lanzador limita RAM disponible y, cuando se usa CUDA, VRAM libre.

Los checkpoints guardan pesos, optimizador, progreso, curvas, RNG y estado cada 16 pasos y al
final de cada etapa. La reanudación repite decisiones deterministas de búsqueda y verifica el
historial del atlas, reutilizando evaluaciones completas. Una interrupción puede repetir como
máximo el intervalo pendiente de un entrenamiento por trabajador, además de trabajo no entrenado
de verificación/propuesta. La función de pérdida y el orden de minibatches no cambian al reanudar.

Los resultados finales y punteros se publican atómicamente, con hashes y fsync. Se conservan dos
generaciones del checkpoint; las generaciones supersedidas creadas por el nuevo motor se eliminan
después de publicar la siguiente. Los resultados históricos no se borran. Un archivo corrupto se
rechaza y requiere inspección: su mera existencia no lo convierte en un trabajo completo.

Un bloqueo por campaña y otro por linaje impiden escritores simultáneos. El marcador `STOP` en la
carpeta de la campaña evita despachar nuevos trabajos; los que ya comenzaron pueden terminar.
Un corte de proceso se recupera con la misma orden. No se instala autoarranque al encender el PC.

## Requisitos antes de una campaña concluyente

El piloto debe pasar integridad, controles neutros, aislamiento, reanudación y cobertura. Se deben
examinar los fracasos, no aumentar automáticamente el presupuesto hasta encontrar resultados
positivos. La selección de diseño que use este piloto exige nuevas semillas y tareas para confirmar.

La campaña posterior necesita protocolo congelado y tamaño de muestra elegido antes de ver sus
resultados; no reutilizará la regla R1.2 de dos miradas con intervalos ordinarios para declarar eficacia.
La unidad estadística será el linaje, con familias y receptores como factores explícitos. Deben
separarse utilidad de las piezas, diversidad funcional y superioridad de un algoritmo de búsqueda.

Permanecen pendientes la replicación externa de estructura, Gate U y su replicación, el factorial
estructura por regla de actualización y la validación contextual suficiente para GALAXY.3.
El gate anterior no se debilita para aprobar este piloto. Si se decide aplazar la búsqueda de
optimizadores, esa modificación del alcance requerirá una enmienda explícita previa.
