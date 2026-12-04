# Protocolo congelable de Phase 3.5

## Pregunta causal

¿Un organismo inicialmente subdimensionado detecta falta de capacidad, decide cuándo y cuánto
crecer, y obtiene una mejor relación desempeño/cómputo que controles estáticos o calendarios de
crecimiento sin diagnóstico?

Phase 3.5 aísla crecimiento. No evoluciona genotipos, no cambia Phase 4 y no usa poda como posible
confusor. La tarea primaria es clasificación estacionaria CIFAR-10: imagen natural real, diez
clases y dificultad suficiente para que un MLP de ancho 16 esté deliberadamente limitado.

## Separación de datos

El train oficial de CIFAR-10 se divide estratificadamente una sola vez:

- 80% actualiza pesos;
- 10% `development` alimenta exclusivamente el diagnóstico estructural;
- 10% `validation` reporta y selecciona el protocolo, pero nunca decide acciones;
- el test oficial permanece sellado hasta congelar configuración, semillas y análisis.

El manifiesto registra índices, hashes y estadísticas de normalización calculadas sólo desde train.
Los pilotos y ajustes no pueden cargar el test oficial.

## Anatomía y acciones

El organismo nace como MLP `3072 -> 16 -> 10`, aproximadamente 49 mil parámetros. `WIDEN` recorre
`16,32,64,128,256,512,1024` mediante Net2Wider transaccional; después puede insertar hasta dos
bloques residuales Net2Deeper. Todas las mutaciones preservan inicialmente la función, migran
AdamW, ejecutan shadow validation y respetan un cap duro de ocho millones de parámetros.
La tolerancia absoluta FP32 queda en `2e-4` y la relativa en `2e-5`, manteniendo acuerdo de
predicción, finitud, validez de optimizer y shock de loss como comprobaciones independientes. Esta
tolerancia cubre acumulación numérica medida en duplicaciones sucesivas; no permite cambios
semánticos silenciosos.

La decisión adaptativa exige evidencia persistente: plateau en `development`, bajo desempeño,
capacidad representacional utilizada, brecha de generalización acotada, cooldown y presupuesto.
El controlador registra también el crédito posterior de cada crecimiento; no se interpreta una
acción como útil sólo porque haya ocurrido. El crédito se mide 500 pasos después como reducción
relativa de loss en `development` y se etiqueta útil desde una ganancia de `0.2%`.

## Controles pareados

| Condición | Controla |
|---|---|
| `STATIC_SMALL` | aprendizaje sin capacidad adicional |
| `ADAPTIVE` | diagnóstico y calendario endógeno |
| `STATIC_FINAL` | misma anatomía final desde el paso cero; techo de capacidad |
| `STATIC_COMPUTE` | misma exposición y cómputo acumulado aproximado |
| `YOKED_COMPUTE` | mismas acciones, anatomía final y MACs, pero tiempos no diagnósticos |

Los tres últimos controles se generan por semilla después del run adaptativo correspondiente, sin
mirar validación sellada ni test. Se reportan parámetros-paso, MACs-paso teóricos, GPU-seconds,
VRAM, trayectoria de accuracy y área bajo la curva de aprendizaje.

## Hipótesis preespecificadas

1. `ADAPTIVE > STATIC_SMALL` en validation final y área bajo la curva.
2. `ADAPTIVE` queda en el frente desempeño-cómputo respecto a `STATIC_FINAL`.
3. `ADAPTIVE > STATIC_COMPUTE` indicaría valor del calendario/estructura, no sólo gasto.
4. `ADAPTIVE > YOKED_COMPUTE` indicaría valor de decidir cuándo crecer.

Cinco semillas pareadas constituyen el conjunto canónico inicial. Se informan diferencias pareadas,
IC95% t de Student y conteo direccional. Un IC que cruce cero no permite afirmar superioridad.
Cada vida canónica usa 12.000 optimizer steps: el piloto mostró que 3.000 pasos sólo permiten la
primera respuesta y que la trayectoria hacia millones aparece aproximadamente entre 2.400 y 6.300
pasos. La cola restante observa si el organismo se detiene, generaliza o entra en sobreajuste.

## Secuencia anti-filtración

1. Pruebas y smoke CPU.
2. Pilotos GPU sin test para calibrar estabilidad y presión de capacidad.
3. Congelación del protocolo y hashes.
4. Cinco semillas canónicas, todavía sin test.
5. Análisis de validation según este documento.
6. Apertura única del test oficial y reporte de todos los controles, incluso resultados negativos.
