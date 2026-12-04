# Siguiente paso después de GALAXY.5.1

Recomiendo un piloto GALAXY.5.2 centrado en oportunidades causales de adaptación y memoria. No repetiría el mismo experimento sólo aumentando complejidad del controlador: el mejor menú auditado favoreció aislamiento en 8/8 receptores, y la regresión rindió igual que el ensemble. Este plan no está ejecutado.

## Primero comprobar que existe algo útil que aprender

Construir una pequeña matriz nueva con tres situaciones: capacidad para aislar con holgura, presupuesto de ramas que obligue a reutilizar estructura y tareas donde adaptar un componente compartido ofrezca transferencia verificable. La condición de reutilización no debe penalizar arbitrariamente congelar; debe representar un límite real de parámetros, estado o cómputo. Antes de entrenar otra política, medir con twins largos si el menú contiene acciones no aisladas que mejoren bajo esas restricciones. Si no existen, revisar el espacio de intervenciones o la fábrica, no culpar al selector.

Separar una segunda matriz de memoria episódica: medir segunda llamada, reset y permutación, y exigir una pérdida causal verificable al retirar el estado. No usar conservación de A como sustituto de ese criterio. El resultado actual obliga a mantener esa pregunta abierta.

## Controles y aprendizaje

Mantener como controles aislamiento con selección corta, ridge, el ensemble 5.1 congelado y controles estáticos razonables. Probar como hipótesis nueva una selección larga simple restringida a aislamiento; no atribuirle retrospectivamente un resultado que no se evaluó aquí como política separada. Declarar el coste del controlador y la generación de etiquetas.

Ampliar después a trayectorias más largas con historia explícita, cambios de presupuesto y señales causales de ablación. Empezar con predicción supervisada/contextual; usar RL cuando haya decisiones con consecuencias retardadas que el ensayo de una intervención no capture. No entrenar simultáneamente fábrica, ADN, routing y poda sin ablaciones identificables.

La selección de 5.1 añadió 39 ramas y retiró 26. Una ablación nueva puede distinguir si ayudaron durante el aprendizaje o si fueron crecimientos innecesarios. Comparar crecimiento temporal, crecimiento bloqueado y NOOP con streams iguales, sin concluir que una rama podada fue causalmente útil sólo porque estuvo presente.

## Criterios antes de ampliar

Congelar protocolo y semillas nuevas. Verificar techo finito y cobertura de acciones; después probar selección y trayectorias externas. Mantener los tres recorridos, pero añadir daño controlado que reduzca capacidad antes de medir recuperación: una mediana de 0 pasos por retención intacta no prueba reaprendizaje. Evaluar estadística primaria con conteos exactos y conservar el número de réplicas fijado; no resolver un resultado limítrofe eligiendo después la variante favorable.

Avanzar sólo si el controlador aprovecha oportunidades de adaptación verificadas y conserva lo anterior dentro de márgenes explícitos. Si la mejor estrategia sigue siendo aislamiento, conservarla como resultado válido y concentrar el esfuerzo en capacidad/transferencia/memoria, no en hacer más sofisticado el selector por sí mismo.
