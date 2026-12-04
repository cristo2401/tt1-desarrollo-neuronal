# GALAXY.2 R1.3 Campaña independiente de descubrimiento

Esta campaña conserva el presupuesto completo por linaje y sustituye las dos miradas de R1.2 por
una matriz fija de **288 linajes**: doce mecanismos, seis métodos y cuatro semillas de búsqueda.
Las semillas pertenecen a un namespace nuevo. El piloto corregido, la calibración de hardware y
sus diagnósticos de memoria quedan excluidos de las observaciones de esta campaña.

## Hipótesis y alcance

Se estudian por separado la utilidad de las piezas frente a NOOP y controles estáticos, y la
diversidad/calidad de la búsqueda frente a otros métodos. Una ventaja de un programa no prueba
superioridad de MAP-Elites; una ausencia de superioridad de MAP-Elites tampoco vuelve inútil
automáticamente cada programa del atlas. Las reglas del gate final permanecen intactas y no
se concede un pase a GALAXY.3 con esta campaña interna por sí sola.

El diseño es descubrimiento replicado sobre doce mecanismos procedurales, con evaluación
held-out y perturbación de escala. No es todavía confirmación en modalidades reales ni evidencia
de generalización a todas las familias de problemas. Cuatro semillas por mecanismo permiten
estimar heterogeneidad inicial; no garantizan potencia para detectar efectos pequeños.

## Presupuesto invariable

Por linaje: hasta 4096 propuestas para obtener 512 programas cortos, 96 promociones medias y
16 largas. Los presupuestos de entrenamiento son 32, 128 y 512 actualizaciones, con una, tres
y ocho semillas de entrenamiento respectivamente. Las semillas internas no son réplicas
independientes de búsqueda. Se conservan auditorías aleatorias de rechazados y sus propensiones,
paneles locked posteriores al freeze y controles del campeón por parámetros y MAC.

El campeón se elige exclusivamente con `LONG_SEARCH_INNER`, antes de abrir locked/frozen.
No cambia la función de calidad a partir de los resultados de calibración. Cada procedimiento usa
la misma matriz de semillas/paneles; los resultados negativos y los fallos se conservan.
Un fallo de ejecución detiene nuevos despachos y requiere inspección, no reemplazo selectivo.

La configuración exacta está en `configs/discovery_r1_3.json`. Se congelan el código científico,
dependencias, configuración y las herramientas de análisis antes del primer trabajo. No se edita
el motor durante la campaña. Una modificación científica posterior exige una nueva revisión.

## Análisis fijado antes de ejecutar

La unidad es el linaje de búsqueda. Los siete contrastes principales son MAP frente a NOOP,
estático igualado por parámetros y estático igualado por MAC; y el QD de MAP frente a uniforme,
caminata de mutaciones, evolución regularizada y descriptor aleatorio. Se usa bootstrap jerárquico
pareado por mecanismo y semilla, con 20000 remuestreos y ajuste Bonferroni para esos siete
intervalos. Son intervalos aproximados en una colección finita de tareas, no garantía de cobertura
exacta ni de generalización universal. Los resultados por familia y de enumeración son descriptivos.

Un control no factible se registra como ausente; no se imputa cero ni se declara superioridad
frente a él. No se calcula una conclusión final con una matriz parcial. Se pueden inspeccionar
progreso, estabilidad y fallos sin parar por eficacia. No habrá ampliación automática hasta ganar.

## Uso causal del estado y contexto

Después de terminar la búsqueda, los 72 campeones de linajes episódicos, de todos los métodos,
se evalúan sin entrenar en 1024 ejemplos nuevos por linaje. Se informa precisión de cada llamada,
estado natural, reinicio entre llamadas y ocho permutaciones sin autoemparejamiento del estado.
La intervención conserva los pesos y el panel. Un NOOP debe ser invariante a las intervenciones.
La diferencia natural menos estado permutado es diagnóstica de uso de la correspondencia
episódica; no equivale a retención a largo plazo ni a beneficio de entrenar con memoria.

Por regla previa se evalúan los 48 campeones MAP, sin escoger el mejor método observado, en
tres receptores: anchos 16 antes y después del cuerpo, y ancho 32 después del cuerpo. Los 144
pares están anidados en 48 linajes. Cada uno sigue A→B→inferencia→reaprendizaje A, con NOOP,
control desde cero y lesión/reparación separada. Se usan 128/128/64 actualizaciones y 512 ejemplos
por panel. Los optimizadores se reinician entre etapas de igual forma en ambos brazos.

El piloto de memoria motivó estas intervenciones: la mera escritura de estado no demuestra
recuerdo útil. Los mecanismos nuevos, ablaciones de vecindario/interacciones, replicación externa,
Gate U y el factorial siguen siendo trabajo posterior; la campaña no los declara resueltos.

## Operación reanudable

El paralelismo se elige por la calibración de tiempo, no por precisión. El monitor usa el entorno
Mamba existente, deja margen para el escritorio, registra recursos y no habilita autoarranque.
Cada sesión tiene un máximo operativo de dos horas; un corte pausa la matriz, no la cambia.
La misma orden reanuda los checkpoints y valida los linajes terminados antes de omitirlos.
El intervalo máximo de entrenamiento pendiente es de 16 actualizaciones por trabajador.

El monitor diferencia ejecución completa, pausa reanudable y fallo. Un resultado en disco no
cuenta como terminado hasta verificar hash, protocolo e integridad del atlas. Ninguna de esas
condiciones operativas es equivalente a aprobar una hipótesis científica.
