# Siguiente paso: GALAXY.5.1, controlador contextual de plasticidad

GALAXY.5.0 está completada, no se reabre para ajustar resultados. La prioridad no es volver a construir toda GALAXY.2, sino aprender a utilizar y proteger las piezas en un organismo persistente. El fallo espacial queda como diagnóstico localizado que podría requerir nuevas propuestas si se demuestra un techo de fábrica.

## Pregunta

¿Puede un controlador decidir **dónde crecer, qué reutilizar, qué congelar y qué dejar aprender**, mejorando adquisición y conservación frente a SHORT, replay fijo e aislamiento fijo, bajo restricciones explícitas?

La motivación es concreta: replay mejoró la retención, aislamiento fue aún mejor en precisión final, y la adquisición espacial permanece baja. El control de plasticidad tiene que formar parte de las acciones; elegir sólo un programa no basta.

## Diseño que debe fijarse antes de entrenar 5.1

1. **Contrato longitudinal.** Entrada: necesidad de la tarea, anatomía/rutas, estado de aprendizaje, métricas internas de tareas previas, presupuesto, incertidumbre e historial. No usar etiquetas outer. Acción: NOOP/reutilización, parche nuevo, máscara de congelación, presupuesto de replay, propuesta de cierre/poda. Los cambios físicos conservan neutralidad, presupuestos y rollback certificados.
2. **Datos nuevos con twins.** Usar los registros 5.0 como desarrollo y diagnóstico, no como nueva evaluación independiente. Crear linajes y secuencias nuevos; separar train/calibration/test por contexto y estructura. Comparar varias acciones desde el mismo checkpoint. Observar al azar acciones no seleccionadas y entrenamientos largos de propuestas rechazadas: los datos de commits actuales son selectivos y no son contrafactuales completos.
3. **Compatibilidad antes de RL.** Recalibrar predictor para múltiples ramas, heads y regímenes de plasticidad. Comparar residual aprendido, regresión simple, SHORT y reglas de congelación sencillas; medir calibración, incertidumbre y fallback. La mejora de R3 no se transporta automáticamente a este dominio.
4. **Control aprendido acotado.** Primero selección contextual con objetivo explícito y restricciones de conservación/costo. Introducir RL sólo si la ventaja depende de consecuencias diferidas que los baselines miopes no capturan; comparar siempre con políticas fijas y un lookahead de costo igualado. No entrenar simultáneamente fábrica, controlador, ADN y genoma.
5. **Diagnóstico espacial y de memoria.** Separar GRID_MULTISCALE de GRID_EPISODIC. Medir techo del menú con evaluación larga auditada, oportunidad de selección y uso causal del estado. Sólo si falta oportunidad, abrir una revisión limitada de fábrica con hipótesis concretas; no modificar retrospectivamente GALAXY.2 ni vender memoria como precisión conjunta.
6. **Evaluación prospectiva.** Nuevas secuencias y semillas, tres recorridos, curvas de todas las tareas, censura de recuperación, intervenciones de memoria, controles de tamaño y presupuesto total. Añadir controles con el mismo número de updates útiles para separar efectos de la búsqueda del mayor entrenamiento de las redes fijas.

## Avances posteriores, no ejecutados en 5.0

- Reutilización causal de ramas frente a reconstrucción desde cero; consolidación y reactivación aprendidas, no sólo la capacidad técnica de restaurar archivos.
- Secuencias más largas para probar que poda/archivo evitan expansión monótona.
- Routing por entrada y ejecución realmente condicional, contrastados con el límite task-aware actual.
- Ampliación progresiva de capacidad y nuevo benchmark CPU/GPU; el piloto de miles de parámetros no predice comportamiento a cientos de miles o millones.
- Interfaces para otras dimensiones/modalidades y tareas externas. No declarar generalización a lenguaje, visión natural o RL a partir de SET/GRID sintéticos.

## Condición de avance

Mantener adquisición/retención con restricciones preregistradas y mostrar que el controlador aporta frente a reglas fijas de protección, contando su costo. Si no supera las reglas sencillas, conservarlas como componente operativo y registrar el resultado; no ampliar indefinidamente el modelo sólo para buscar un promedio mejor.

Este documento es una propuesta posterior al piloto. **GALAXY.5.1 no se ha entrenado ni ejecutado**, y GALAXY.5 completa sigue abierta.
