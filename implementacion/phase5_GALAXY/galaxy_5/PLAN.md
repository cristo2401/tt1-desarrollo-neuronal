# GALAXY.5 — Desarrollo continuo del organismo

## Pregunta y alcance

¿Puede un organismo persistente adquirir capacidades, conservar las anteriores y reutilizar o retirar estructura bajo un presupuesto explícito? GALAXY.4.6-R3 mejoró la selección de una inserción, pero no resolvió conservación de A ni validó decisiones sucesivas sobre múltiples ramas.

La ruta será incremental:

1. **5.0, piloto instrumental y causal:** mismo organismo, tres tareas, rutas y salidas identificadas por tarea; crecimiento desde primitivas; replay acotado; referencia de aislamiento; poda auditada; tres recorridos y checkpoints recuperables.
2. **5.1, controlador contextual:** reunir transiciones longitudinales nuevas y recalibrar compatibilidad/ADN para anatomías múltiples. Comparar ensayo corto, selector aprendido y controles simples antes de introducir RL. R3 no se extrapola silenciosamente fuera de su soporte.
3. **5.2, decisiones de desarrollo aprendidas:** aprender cuándo crecer, reutilizar, cerrar, reactivar o podar; recompensas y restricciones separadas para adquisición, retención, costo y recuperación. Evaluación temporal y por linajes no vistos.
4. **5.3, consolidación y generalización:** secuencias más largas, cambios de familia y dimensiones mediante interfaces explícitas, inferencia de tarea frente al límite task-aware, presupuestos igualados y ablaciones de memoria y routing.
5. **Cierre de GALAXY.5:** comparar con baselines fuertes, probar que el crecimiento aporta más que replay o capacidad fija, evitar expansión monótona y cuantificar transferencia/olvido/recuperación con incertidumbre. El éxito de 5.0 por sí solo no cierra esta fase ni autoriza afirmar aprendizaje autónomo del genoma.

Las escalas de adaptación se separan: en 5.0 aprende el fenotipo, mientras fábrica, selección por ensayo y reglas homeostáticas permanecen fijas. ADN/genoma aprendidos y RL quedan sujetos a evidencia posterior. No se abren las reservas históricas ni se reescriben resultados previos.

Protocolo ejecutable inicial: [GALAXY.5.0](galaxy_5_0/PROTOCOL.md).
