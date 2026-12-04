# Phase 5.7 — opciones genéticas temporales y recompensa del organismo

Estado inicial: `PREREGISTERED_NOT_RUN`.

Phase 5.7 conserva como entradas inmutables los resultados y controladores de 5.5/5.6. No añade
nuevas familias de módulos. Cambia el mecanismo que falló: asignación temporal de crédito al genoma.

El actor fenotípico rápido se copia del mejor controlador fenotípico y queda congelado. Un GRU lento
resume la secuencia de descriptores, recompensas y presiones estructurales. Elige una de cinco opciones:
mantener; comprometer el experto actualmente elegido; debilitar el gen dominante; borrar memoria;
o consolidar el experto y decaer competidores. El genoma influye logits futuros mediante compuertas
contextuales. Ninguna entrada contiene task-ID, necesidad o familia.

PPO se entrena ejecutando organismos reales en `T_EVO_P5`: cada transición incluye entrenamiento del
organismo y evaluación de adquisición/retención. La recompensa penaliza daño, parámetros y escrituras.
El banco empírico solo aporta una estimación previa de utilidad; no constituye la recompensa final.

Antes de la campaña se congelará la semilla mediana. En semillas nuevas se comparará contra el mismo
controlador con genoma congelado, memoria GRU reiniciada en cada tarea, genoma seguro 5.6, genoma v1,
fenotipo puro, azar y MLP. Se repetirán adquisición, inferencia cronológica congelada y recuperación.
La unidad estadística es la vida completa y los criterios están fijados en el JSON de configuración.

