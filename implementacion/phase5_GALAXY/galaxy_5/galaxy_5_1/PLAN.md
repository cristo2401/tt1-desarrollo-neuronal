# GALAXY.5.1 Control aprendido de plasticidad

La pregunta es si un controlador entrenado con contrafactuales puede combinar adquisición y conservación mejor que congelar siempre lo anterior, la regla más fuerte de GALAXY.5.0. El piloto anterior permanece intacto. No se presupone que usar una red neuronal o RL mejore una regla sencilla.

## Alcance

El controlador elige conjuntamente un programa construido con primitivas y un régimen de plasticidad: aislamiento, adaptación del cuerpo con módulos congelados, replay del 25% o replay del 50%. El lugar de inserción sigue siendo PRE_BODY; la identidad de tarea sigue disponible y la poda conserva su guardia fija. Esta etapa no aprende ubicaciones, un generador, routing por entrada ni poda autónoma.

## Recorrido

1. Congelar un protocolo nuevo, con contextos y estructuras candidatos separados en entrenamiento, calibración y evaluación.
2. Obtener resultados cortos y largos de todas las acciones en entrenamiento y calibración, incluidos NOOP y candidatos uniformes. Mantener checkpoints por segmento y un linaje persistente A→B→C.
3. Aprender la diferencia entre respuesta corta y larga mediante regresión regularizada y un pequeño conjunto de redes residuales. Elegir su configuración sólo en calibración.
4. Comparar el controlador congelado con aislamiento, replay fijo, selección corta, regresión y una anatomía estática con presupuesto de actualizaciones equivalente.
5. Sellar las decisiones; ejecutar inferencia externa, perturbaciones causales de memoria, recuperación frente a inicialización nueva y un pequeño atlas contrafactual externo.
6. Concluir separadamente sobre seguridad, predicción, selección, retención, capacidad espacial y coste. Si el controlador no supera aislamiento, conservar esa regla y localizar el siguiente cuello de botella; no buscar mejoras sobre las mismas semillas externas.

## Entregables

Código reproducible, pruebas de congelación y reanudación exacta, protocolo sellado, checkpoints, modelos del controlador, resultados con intervalos por contexto y recomendaciones condicionadas a la evidencia. El protocolo y el informe final estarán separados; cualquier análisis posterior se marcará exploratorio.
