# GALAXY.5.1 Protocolo previo a resultados

## Hipótesis y criterio de decisión

La hipótesis primaria es que LEARNED mejora la media externa A/B/C al terminar C frente a ISOLATE. Se exige una diferencia media ≥0,5 puntos porcentuales, límite inferior del IC95% >0 y no inferioridad de retención A/B con límite inferior ≥−2 pp. Cobertura de anclas ≥90% en cada familia. Es una conjunción de criterios, no una búsqueda del mejor contraste. Las restantes comparaciones son secundarias, sin corrección por multiplicidad.

La unidad independiente es el contexto, no el programa ni la actualización. Bootstrap pareado de 10.000 réplicas estratificado por familia y orden. No se extrapolará a texto real, RL, nuevas dimensiones, otros sitios de implante ni escalas grandes.

## Particiones y tareas

32 contextos TRAIN, 16 CAL, 32 EVAL, mitad SET y mitad GRID, órdenes equilibrados. Namespace GALAXY51_CONTROL_20261023_V1. A es un ancla lineal, 256 actualizaciones, cualificada por precisión inner ≥85%; no se sustituye una ancla fallida. B/C son SET_EPISODIC y SET_COMPOSITION o GRID_MULTISCALE y GRID_EPISODIC, en ambos órdenes.

Los grafos físicos candidatos Q se agrupan por layout, operaciones, aristas y salida, ignorando valores de parámetros. Un hash independiente asigna grupos 60/20/20 a TRAIN/CAL/EVAL. El filtro se aplica antes de describir y seleccionar los candidatos. Las anclas P quedan fuera de esta separación estructural: no se afirma que toda subestructura elemental sea desconocida. Contextos y semillas también son disjuntos. El conjunto EVAL no se usa para ajustar el predictor o elegir hiperparámetros.

## Banco y acciones

Construcción G1/M1 y descriptores funcionales/espaciales heredados y congelados. Banco de 512 programas válidos únicos por tarea y contexto, máximo 64.000 intentos. De los 8 índices de la heurística FUNCTIONAL/ SPATIAL se sortean 2 sin reemplazo (probabilidad marginal 2/8); otros 2 se sortean del resto del banco (2/504). Se añade NOOP. El sorteo es independiente de etiquetas. No representa todo el espacio de programas.

Cada uno de los 5 programas se combina con 4 regímenes: ISOLATE (cuerpo y módulos antiguos congelados, sin replay), BODY8 (módulos antiguos congelados, cuerpo y cabezas/rutas adaptables con replay8), REPLAY8 (adaptación completa, 24 unidades actuales y 8 antiguas), REPLAY16 (16 y 16). ISOLATE sólo entrena cabeza/rutas actuales y módulo nuevo. BODY8 permite adaptar cabezas/rutas antiguas; por tanto no promete conservación exacta. Una unidad episódica contiene las dos llamadas. Replay conserva 128 unidades por tarea antigua, con rotación equilibrada de tareas. Máximo 2 ramas nuevas y 9.200 parámetros residentes, inserción neutral y poda con guardia de 5.0.

Twins comparten receptor, inicialización de programa y streams. Probe128 y largo1024 parten del mismo receptor original, no de pesos del probe. Todos los regímenes reciben igual número total de unidades por actualización, pero no iguales ejemplos ni FLOPs cuando cambia la mezcla episódica. Se registran ejemplos, actualizaciones y tiempo.

## Entrenamiento del controlador

En TRAIN/CAL se evalúan las 20 acciones cortas y largas por etapa. Para continuar de B a C se escoge una acción uniformemente entre las 20, con propensión 1/20, sin utilizar su resultado. El receptor C procede de esta política de comportamiento, no de un campeón. Los resultados largos no seleccionados quedan disponibles en TRAIN/CAL: no hay sesgo de observar sólo ganadores. La distribución de receptores C al desplegar otro selector puede diferir; se informará como limitación.

Features permitidas: estructura codificada, descriptores sin etiquetas, régimen, familia, etapa, anatomía y presupuesto, métricas inner previas y cortas. Targets: residuales largo−corto de precisión actual, media y mínimo de tareas antiguas. No se incluyen outer, valores largos del candidato en despliegue ni IDs/semillas como features.

Regresión ridge con penalizaciones 1/10/100 y conjunto de 3 MLP 128→64→3, GELU, 600 pasos AdamW, lr0,002, weight decay0,001. Estandarización sólo TRAIN, targets en fracción de precisión. El MLP aprende correcciones, no una política RL. Calibración elige por arrepentimiento medio de selección en CAL: familia ridge/MLP, mezcla residual α∈{0,0.5,1} y penalización de incertidumbre λ∈{0,0.5,1} para MLP. α=0 identifica retorno explícito a SHORT, no éxito de aprendizaje. RIDGE compara penalizaciones y α por el mismo criterio. Desempates favorecen el modelo más simple. No se reentrena sobre CAL.

Utilidad U=(precisión actual+(n−1)×media antigua)/n −0,002×parámetros añadidos/3072. Incertidumbre es desviación estándar entre predicciones de U del ensemble, no garantía probabilística. Un crecimiento debe superar por ≥0,005 a la mejor acción NOOP permitida. Se documentan error de predicción, selección y frecuencia de regímenes.

## Evaluación y controles

Políticas EVAL: ISOLATE, REPLAY8, SHORT, RIDGE, LEARNED, FIXED_REPLAY. Las cuatro primeras dinámicas y LEARNED calculan las mismas 20 pruebas cortas; ISOLATE/REPLAY8 restringen su elección al régimen indicado. SHORT usa U corto. RIDGE/LEARNED predicen U largo. Cada commit usa1024 actualizaciones. FIXED_REPLAY instala dos ramas estáticas de3072 parámetros después de A y recibe3584 actualizaciones por tarea (20×128+1024); se audita además el horizonte1024. Igualar actualizaciones no iguala FLOPs. Coste de entrenamiento/calibración del controlador se informa aparte, no se amortiza ficticiamente.

Tres pasadas: adquisición A→B→C; inferencia externa congelada con reset/permutación de memoria; recuperación secuencial A→B→C con anatomía fija, sin replay/congelación,512 actualizaciones y comparación scratch de igual anatomía. Umbral personal inner adquirido−1pp y común80%, curvas0/32/64/128/256/512 y censura explícita. Ninguna decisión usa los paneles externos.

Tras sellar todas las decisiones, el auditor entrena las20 opciones largas de B en los primeros4 contextos EVAL por familia (8 receptores). Reporta techo finito y arrepentimiento externo por selector; no retroalimenta el controlador. También separa precisión espacial, uso causal de memoria y conservación de A. Este diagnóstico acotado no demuestra generalización de todo el espacio ni optimalidad.

## Operación y trazabilidad

Python del entorno Mamba ml-repro-pytorch. Hasta12 workers CPU; medir CPU/CUDA en fixture técnico y usar la opción más rápida para organismos pequeños. Controlador en CPU por defecto, coste declarado. Checkpoint atómico cada16 actualizaciones, dos generaciones y RNG/optimizador/identidad verificados. Sesiones máximas2h reanudables, guardia de recursos, presupuesto de artefactos24GiB. Código/protocolo/dependencias sellados antes de ciencia. Worker aislado sin red, sin pruebas humanas selladas, sin resultados históricos ni auditor. Auditor externo sólo tras el sello de decisiones. Las fases históricas permanecen intactas.
