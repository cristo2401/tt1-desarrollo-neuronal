# GALAXY.2 R1.4 R2 Revisión focalizada de medición y cobertura

R2 conserva la primera calibración fallida y modifica sólo el alcance de la lesión científica,
con semillas nuevas de desarrollo. Véase [la enmienda](./CALIBRATION_AMENDMENT.md). No se abrió
la evaluación principal de la primera versión ni se relajaron sus umbrales.

## Objetivo y frontera de la fase

GALAXY.2 construye una fábrica causal y un atlas auditable de piezas. No necesita resolver aquí
la homeostasis aprendida, la política de crecimiento y poda, ni la memoria continua del organismo
completo: corresponden a las fases posteriores. Sí necesita medir de forma interpretable qué
aporta una pieza, qué perjudica y bajo qué condiciones. Un resultado negativo correctamente
medido es una etiqueta útil, no necesariamente un fracaso de la fábrica.

R1.3-P1 conserva su análisis y sus gates sin modificaciones. R1.4 es una extensión prospectiva
de evaluación sobre estructuras existentes, motivada por sus resultados; no es una nueva réplica
independiente de búsqueda ni confirmación externa. El gate anterior exigía atribución a MAP,
además de utilidad. Esta revisión no declara retrospectivamente cumplida esa condición, no
elimina Gate U ni su factorial y no autoriza por sí sola GALAXY.3.

## Selección fijada antes de evaluar

Se auditan los controles de los 288 campeones originales, de seis métodos. La matriz experimental
usa MAP-Elites, caminata y uniforme: 12 mecanismos × 4 semillas fuente × 3 métodos = 144 linajes.
Por linaje se toma el campeón elegido anteriormente en LONG_SEARCH_INNER y un programa aleatorio
entre los cortos válidos no promovidos a medium, sin mirar su resultado en paneles nuevos.
Se registra probabilidad 1/N y el conjunto elegible se determina exclusivamente con la campaña
anterior. No se reemplazan programas fallidos ni se prolonga la muestra hasta obtener eficacia.

Son 288 ocurrencias de programas × tres receptores, anchos 16 PRE_BODY, 16 POST_BODY y
32 POST_BODY: **864 comparaciones contextuales**. No son 864 búsquedas independientes. Padres,
datos y streams están emparejados entre métodos y selecciones para cada semilla fuente y receptor.
Los 144 padres y sus trayectorias NOOP se calculan una vez y se reutilizan con identidad verificada.
La muestra incluye negativos y candidatos rechazados por promoción, no sólo ganadores.

## Controles de recursos con todos sus parámetros activos

Cada pieza tiene dos controles estáticos independientes de sus operaciones: uno con el mismo
número de parámetros del bloque, otro con el mismo número de MAC forward lógicos. El receptor
y el gate escalar son comunes. La familia estática es una proyección sin bias 48→r→48 con TANH
y un resto menor de 96 conexiones ponderadas usadas en el forward. P=96r+resto parámetros y
MAC=8P. Los parámetros del resto multiplican características reales; no son relleno inactivo.
P=0 usa TANH fija. Esto permite cubrir tamaños cero y tamaños que la malla afín anterior omitía.
Si un objetivo no es representable exactamente, el programa falla la validación de cobertura;
no se redondea en silencio ni se relaja una tolerancia después de observar el resultado.

Dos controles idénticos comparten evaluación y se identifican como el mismo control, no como
réplicas independientes. Los controles son baselines humanos explícitos, no vocabulario de
búsqueda. No se abren las plantillas humanas selladas. No se atribuye al buscador haber creado
esta familia estática. La factibilidad del matching no prueba superioridad frente al control.

La igualdad en MAC no iguala toda operación elemental, estado, kernel, latencia, energía ni coste
de búsqueda. Se registran no linealidades, conexiones, tiempos y coste de estado por separado;
no se afirma eficiencia global a partir de MAC. Los estáticos no tienen memoria recurrente.

## Ancla aprendible y calibración separada

A es una clasificación balanceada por el signo de una proyección lineal densa de la media de los
ocho tokens. La regla docente sólo construye etiquetas; nunca se introduce en las primitivas ni
en los programas. Su dirección cambia con la semilla, y mantiene la interfaz B×8×48→binario.
Train, qualification, evaluación y retorno tienen datos distintos. Es una capacidad controlada
aprendible, no evidencia de retención en una tarea real compleja.

Antes de abrir la evaluación principal se calibran 18 padres de desarrollo: tres layouts, dos
semillas por layout y tres receptores. Se ensayan presupuestos 256, 512 y 1024 y fracciones de
lesión 0,25, 0,50 y 0,75. Se elige el menor presupuesto y luego la menor fracción para los cuales
al menos 90% de los padres alcanza 85% de precisión A y pierde al menos 10 pp tras lesión,
sin caer por debajo de 52%. La selección sólo usa qualification de desarrollo, nunca utilidad
de candidatos. Si ninguno cumple, la matriz principal queda bloqueada; no se elige el mejor
resultado principal ni se amplía automáticamente la grilla.

La lesión pone a cero una máscara Bernoulli fija de todos los parámetros del receptor, cuerpo
y readout, sin lesionar el bloque candidato ni el gate. No se presenta como un porcentaje de
toda la red ampliada. La máscara se deriva de la semilla y se comparte entre brazos;
no se busca una máscara que favorezca al candidato. El presupuesto y la fracción seleccionados
se congelan junto con código, configuración, catálogo y herramientas de análisis antes del estudio.

En la matriz principal se usan exactamente esos presupuestos, sin detener al primer éxito.
La adquisición de A y la lesión se califican con un panel separado del de evaluación. Los padres
que no alcancen las condiciones se conservan y se etiquetan como no informativos para la pregunta
correspondiente: no se reemplazan ni se ocultan. Se informa cobertura y resultados completos,
además de los efectos condicionados por calificación. Un daño no verificable no acredita robustez.

## Tres preguntas separadas

1. **Utilidad y conservación.** Desde el mismo padre aprendido A, inserción neutral del candidato,
   los dos estáticos o NOOP; 256 pasos en B, inferencia B y A, y 128 pasos de retorno A. La estructura
   se reutiliza pero sus pesos se inicializan de nuevo. Optimización AdamW idéntica y reiniciada
   en cada etapa. La mejora B, retención A y AUC de retorno son etiquetas distintas.
2. **Uso causal de estado.** En las tareas B episódicas, sin actualizar pesos: precisión de primera
   y segunda llamada, estado natural, reset y ocho permutaciones sin autoemparejamiento. NOOP y
   estáticos deben ser invariantes. Diferenciar presencia de estado, cambio funcional y utilidad
   de la correspondencia episódica. No es prueba de memoria de muchas tareas a largo plazo.
3. **Reparación bajo daño conocido.** Rama experimental separada: lesionar el padre aprendido A
   ANTES de aprender B, implantar una pieza fresca de forma neutral y entrenar A durante 128 pasos.
   Todos parten del mismo daño y conocimiento previo. No se confunde una tarea ya olvidada por B
   con una lesión efectiva. Es utilidad estructural para reparar el receptor, no regeneración del
   programa ni reactivación de pesos consolidados. Comparar con NOOP y ambos estáticos.

El retorno a A se contrasta además con scratch propio del candidato y scratch propio del NOOP,
ambos de 128 pasos. El contraste de historia no equivale a cómputo total igualado: los padres
tuvieron entrenamiento previo. AUC es precisión integrada durante pasos, no AUC ROC ni segundos
hasta dominar la tarea. Se conservan curvas completas y puntos finales.

## Inferencia y criterios de entrega

Los nueve contrastes principales son precisión B del campeón menos cada uno de NOOP, estático
paramétrico y estático MAC, para los tres métodos. Se promedian receptores por linaje, bootstrap
jerárquico por doce mecanismos y cuatro semillas, 20.000 remuestreos, Bonferroni sobre nueve
intervalos aproximados. No se reutiliza el intervalo anterior como una nueva réplica.

Retención, reparación, uso del estado, no campeones, heterogeneidad y relación entre etiquetas
son diagnósticos descriptivos de esta extensión. Si hay un candidato numéricamente fallido se
registra como rechazo, sin reemplazo ni imputación cero; no se obtiene una conclusión de
superioridad de una matriz incompleta promediando sólo supervivientes. Un fallo de un control,
infraestructura, identidad o NOOP detiene nuevos despachos para inspección.

La entrega de R1.4 exige matriz completa contabilizando rechazos, controles realmente entrenados
con identidad de recursos, proporción de anclas/lesiones informativas y exportación de etiquetas
con procedencia y propensión. No exige que la media de retención sea positiva ni que MAP gane.
Si la adquisición o el daño no califican en suficiente proporción, esa dimensión se informa como
insuficiente; no se transforma en éxito por conveniencia. La decisión de cerrar la fábrica o
revisar el criterio histórico de avance requerirá una evaluación explícita de su alcance.

## Implementación y operación

El código está aislado en `revisions/r1_4_r2/galaxy2_r14`; no se modifican los paquetes congelados R1.3 ni R1.4.
Se usa el entorno Mamba `ml-repro-pytorch` y el wheel core-only R2. Máximo doce trabajadores CPU,
reserva de 12 GiB de RAM y 30 GiB de disco, sesiones de hasta dos horas, sin autoarranque.
El dispositivo se decide por rendimiento técnico, no por precisión. No se cierran procesos ajenos.
Los checkpoints completos de modelo, optimizador, RNG y progreso se publican cada 16 pasos.
Los cortes pierden como máximo ese tramo por entrenamiento; se validan identidades al reanudar.
Una modificación posterior del código congelado requiere otra revisión, no sobrescribir resultados.

El atlas contextual conserva resultados negativos y fallos y enlaza programa, linaje, padre,
receptor y semillas. Un futuro predictor debe particionar por linajes y familias de programas
relacionados, además de contextos, para evitar fuga entre casi duplicados. Esta revisión no
entrena aún compatibilidad, ADN, RL ni una política homeostática.
