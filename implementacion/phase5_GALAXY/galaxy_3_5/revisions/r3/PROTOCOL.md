# GALAXY.3.5 R3 Selección orientada a decisiones y observación espacial

Revisión exploratoria independiente autorizada por «hazlo». Estudia dos hipótesis concretas:
alinear el entrenamiento con la política de dos propuestas y conservar información espacial
que los resúmenes funcionales anteriores eliminaban. R2 conserva sus datos, resultados y parada.
Los datos ya observados son desarrollo para siempre; no se abre la reserva histórica ni se
aprueba automáticamente GALAXY.4. No hay generación de programas, bandido online ni RL continuo.

## Comparaciones fijadas antes de entrenar

1. **D_MLP y D_ATTN:** mismos encoders C1 y C4 de R2, mismos 54 bloques, 1728 pools,
   folds, semillas 3511/3512/3513, 120 épocas y optimizador. Sólo cambia el objetivo.
   C1/C4/C10 congelados, SIZE, uniforme y mantener P son referencias sin nuevos ajustes.
2. **G_BASE, G_MLP y G_CNN:** subestudio GRID prefijado (18 bloques, 576 pools).
   Todos se entrenan sólo en GRID, con el encoder C4 y el nuevo objetivo.
   G_BASE no recibe mapas; G_MLP recibe los mapas aplanados; G_CNN recibe exactamente
   los mismos mapas y aplica dos convoluciones 3×3. La geometría es la cuadrícula real 2×4,
   nunca una lista de instrucciones. El grafo de operaciones continúa en el encoder C4.
   MLP espacial 384→32→32; CNN 48→16→32 y pooling medio/máximo→32.
   Se publican parámetros y tiempos, sin relleno inactivo para igualarlos artificialmente.

Las dos hipótesis son predefinidas y se completan aunque una resulte negativa. Máximo **45 fits**
nuevos (5 configuraciones × 3 folds × 3 semillas), sin búsqueda de hiperparámetros ni expansión
según resultados. Ninguna adaptación A/B de organismos se repite. No se reutiliza el presupuesto
sobrante de R2. Máximo 2 horas activas de ejecución de campaña y 10 GiB adicionales; los tiempos
de implementación y pruebas se informan por separado. Interrupciones conservan progreso.

## Objetivo de decisión

Para cada pool hay 12 pares ordenados de candidatas diferentes. Su utilidad de entrenamiento
es el margen B exterior de la candidata que elegiría la validación interior entre esas dos y P.
Los empates conservan P y después la primera candidata; un fallo consume su plaza.
La distribución de pares es Plackett–Luce con temperatura fija 1 pp, construida con las
predicciones B. Se minimiza el regret esperado entre esos pares más 0,1 veces la pérdida Huber
de márgenes B/A. Esta utilidad sólo usa etiquetas de los linajes de entrenamiento.

Se mantiene la política operacional: ordenar cuatro candidatas, probar dos, elegir con validación
interior y opción P. NOOP está en esa comprobación, no se afirma abstención aprendida previa
a probar. No se usan etiquetas del fold retenido en ajuste, normalización o parada.
El promedio de las tres semillas determina las propuestas. La predicción A se conserva como
diagnóstico y auxiliar, no se introduce retrospectivamente un veto de retención.

## Mapas funcionales anteriores a la decisión

Sólo se leen A_qual y B_train, primeros 64 ejemplos por rol, con episodios íntegros.
Se restaura el padre P al final de A, nunca un checkpoint adaptado a B. Q se inicializa con
la semilla original y se observa sin actualizar pesos. Cada rol reinicia su estado; se conserva
el estado natural entre las dos llamadas de un episodio.

Por posición: media y RMS del receptor, media y RMS de delta P y delta Q, coseno P/Q,
coseno Q/receptor, RMS del gradiente local, producto gradiente/P, producto gradiente/Q y
coseno gradiente/Q. Se promedian ejemplos y canales, no posiciones. Transformación signed-log
de magnitudes; cosenos acotados. Cuatro bloques rol/momento producen 48 canales sobre 2×4;
momentos ausentes se anulan y se identifican mediante las máscaras de receptor de R2.
Los gradientes locales son sensibilidades, no una implementación de Task2Vec/Fisher completo.

Los mapas añaden por pool como máximo 256 llamadas equivalentes al receptor, 1024 a piezas
y 4 backwards, sin ejemplos distintos adicionales ni updates. Cada resultado registra su coste.
No hay programas humanos de CNN en el atlas ni cambios de las primitivas del fenotipo.
La CNN pertenece exclusivamente al evaluador. Ambos encoders de mapas reciben los mismos datos.

## Evaluación y decisión

OOF por linajes históricos, 54 bloques globales o 18 GRID, sin tratar los 1728/576 pools como
réplicas independientes. Reportar márgenes B/A, diferencias por fold/layout, incertidumbre
descriptiva agrupada por bloque y stream, frente a SIZE/C10, contraste D_MLP−C1 y D_ATTN−C4,
G_MLP−G_BASE y G_CNN−G_MLP. Comparar además los estáticos de las mismas dos propuestas.
La última comparación separa arquitectura CNN de información nueva. La permutación espacial
de los mapas se informa sólo como diagnóstico de sensibilidad, nunca como causalidad concluyente.

Una configuración sólo merece planificar confirmación si gana al menos +0,5 pp frente a C10
en su dominio, tiene diferencia positiva en los tres folds y límite inferior descriptivo >0.
Para atribuir valor específico a la CNN se exige además +0,5 pp frente a G_MLP con las mismas
condiciones. Estos criterios exploratorios no rebajan el gate histórico ni autorizan abrir reserva.
Si falla, cerrar R3 sin variantes de rescate. Si pasa, proponer un protocolo independiente
con nuevos linajes y presupuesto antes de confirmar. No declarar generalización a imágenes
naturales, texto o RL a partir de estos mecanismos procedurales.

## Reproducibilidad y recursos

Entorno Mamba existente `ml-repro-pytorch`. Fuentes y protocolo congelados mediante hashes
antes de la extracción científica y del primer ajuste; verificar dependencias heredadas.
Mapas cacheados por pool, checkpoint completo del evaluador cada época con RNG, normalizadores,
optimizador e identidad de datos; dos generaciones atómicas. Exclusión de ejecuciones simultáneas.
Benchmark técnico CPU/CUDA sin etiquetas reales, una sola tarea GPU a la vez, margen mínimo
de 2 GiB libres y allocator limitado a 1 GiB. Si no hay margen, CPU. No detener servicios.
Resultados no finitos detienen el ajuste y no se reemplazan por otra semilla.

Antecedentes: [aprendizaje orientado a decisiones](https://proceedings.mlr.press/v162/mandi22a.html)
y [Task2Vec](https://openaccess.thecvf.com/content_ICCV_2019/html/Achille_Task2Vec_Task_Embedding_for_Meta-Learning_ICCV_2019_paper.html).
Son motivación metodológica; sus garantías no se trasladan automáticamente a este experimento.
