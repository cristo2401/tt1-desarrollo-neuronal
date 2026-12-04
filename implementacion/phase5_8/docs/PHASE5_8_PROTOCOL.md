# Phase 5.8 — genoma neural heredable con atención y residuales

Estado inicial: `PREREGISTERED_NOT_RUN`.

## Motivación

Phase 5.7 demostró que el controlador puede elegir opciones genéticas y que pesos y anatomía
heredados aceleran el reaprendizaje. También falsó la representación genética usada hasta ahora:
siete sesgos escalares de routing no conservaron memoria causal. Phase 5.8 mantiene congelado el
controlador fenotípico fuerte y cambia únicamente qué se hereda y cómo se entrena.

El nuevo genoma es un módulo separado del organismo. Puede contener una cabeza rápida, adaptadores
low-rank residuales, una rama de atención o la composición atención–residual. Se serializa por
separado, se puede reiniciar sin tocar el cuerpo y se puede transferir a un cuerpo recién
inicializado. Esa separación permite pruebas causales que no eran posibles en 5.7.

## Arquitecturas candidatas

- `FAST_HEAD`: proyección genética y clasificador rápido independiente.
- `LOW_RANK_RESIDUAL`: adaptador bottleneck heredable con conexión residual.
- `ATTENTION`: autoatención multi-cabeza heredable sobre la secuencia.
- `ATTENTION_RESIDUAL`: atención, residual gated MLP y adaptador low-rank en una rama genética.

La salida del genoma se suma de forma acotada a los logits del organismo. La inicialización es
neutral: una copia reiniciada no cambia la predicción antes de aprender. El task-ID y la etiqueta de
familia no son entradas del genoma ni del controlador.

## Entrenamiento del genoma

`JOINT` usa solo la pérdida del organismo combinado. `DUAL` añade clasificación explícita desde la
rama genética para evitar que el cuerpo absorba toda la señal. `CONSOLIDATED` agrega una importancia
diagonal estimada al final de cada tarea y penaliza cambios en parámetros genéticos importantes,
además de replay equilibrado. Cuerpo y genoma tienen optimizadores y tasas de aprendizaje separados.

Descubrimiento usa solo `T_EVO_P5`. La regla numérica del JSON elige entre ranks, slots y escalas
dentro de candidatos `CONSOLIDATED`; las variantes `JOINT` y `DUAL` diagnostican el efecto del modo
de entrenamiento pero no pueden ganar. Una vez elegida la mediana de tres semillas, se congelan la
configuración ganadora y la mejor arquitectura alternativa. No se modifican tras mirar semillas
canónicas.

## Tres corridas y causalidad

La primera corrida entrena cuerpo y genoma a lo largo de doce tareas. La segunda repite el historial
en inferencia cronológica con todos los parámetros congelados. La tercera mide curvas de fine-tuning
en familias locales, temporales, relacionales y globales.

En recuperación se comparan: todo heredado; mismo cuerpo con genoma reiniciado; cuerpo nuevo con
genoma heredado; todo nuevo. Para la configuración ganadora también se heredan solamente atención,
residual o cabeza, y se intercambia el genoma entre historias. Un cuerpo auxiliar de igual capacidad
controla que cualquier ventaja no sea solo consecuencia de más parámetros.

La unidad estadística es la vida completa. Se usan diferencias pareadas y bootstrap por vida. Las
particiones oficiales externas permanecen selladas y el controlador no recibe actualizaciones en la
campaña canónica.
