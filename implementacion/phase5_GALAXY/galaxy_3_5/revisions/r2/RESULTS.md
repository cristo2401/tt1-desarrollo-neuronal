# GALAXY.3.5 R2 Resultados

**Estado: campaña R2 completada hasta su parada prefijada por gate de desarrollo.** Se ejecutaron los seis comparadores iniciales; no se habilitan variantes más complejas, calibración ni reserva. Hay mejora exploratoria modesta frente a tamaño, pero no superioridad acreditada de la atención contextual sobre el mejor modelo sencillo. El plan original, R1 y N1 se conservan.

## Qué se ejecutó

270 programas nuevos, en 54 bloques independientes, tres layouts (SET, SEQUENCE, GRID), tres categorías de P y pools de capacidades mixtas/igualadas. Dos mecanismos por layout, cuatro streams, dos inicializaciones y dos sitios. Los 1728 padres aprendieron A con P instalada durante 256 updates y todos superaron 0,85 de precisión de cualificación. En 1498/1728 (86,69 %) se detectó uso de P en ambas mitades del soporte.

Se completaron 15648 brazos B principales, incluidos los del piloto, y 2592 brazos adicionales del diagnóstico de P congelada: **18240 adaptaciones B únicas**, más 1728 establecimientos A. Ningún fallo numérico del organismo. Los controles que coinciden exactamente en tratamiento se comparten; no se cuentan dos veces como evidencia independiente.

Los 1728 contextos tienen observaciones predecisión, sin updates y sin panel exterior. P permanece aprendida; sólo Q se instala neutralmente. La arquitectura implementada mantiene nodos hasta el cruce contextual, distingue canal estructural, respuestas funcionales y receptor, y dispone de residuales y refinamientos acotados. No genera programas ni entrena RL.

## Oportunidad y controles

Diferencias en puntos porcentuales de precisión B a 256 updates. Los intervalos son bootstrap descriptivo agrupado por bloques y streams; no son confirmación en reserva.

| Contraste, 54 bloques / 1728 pools | Diferencia | IC descriptivo 95 % |
|---|---:|---:|
| Uniforme con dos propuestas frente a mantener P | +1,027 pp | [+0,704; +1,407] |
| Tamaño con dos propuestas frente a mantener P | +1,131 pp | [+0,755; +1,596] |
| Referencia cruzada entre inicializaciones frente a tamaño | +0,522 pp | [+0,248; +0,858] |
| Tamaño-primitivas frente a estáticos de las mismas dos propuestas | −3,421 pp | [−4,204; −2,660] |
| Cambio A de tamaño-primitivas frente a mantener P | −2,602 pp | [−3,672; −1,632] |

La referencia cruzada obtiene el ranking de la validación interna de otra inicialización y después comprueba dos candidatas en la inicialización objetivo. No es un selector desplegable ni un techo matemático; indica que existe información aprovechable más allá del tamaño. Su signo es positivo en los tres layouts y al dejar fuera cada bloque. El piloto ya había superado el criterio prefijado: +0,621 pp, cobertura 100 % y 18 estratos.

El máximo elegido mirando el exterior deja +0,880 pp sobre tamaño en desarrollo, pero está sesgado por selección y no se usa como resultado operativo. Los estáticos siguen siendo más fuertes. Una eventual mejora del selector de primitivas no demostraría por sí sola superioridad sobre arquitecturas estáticas.

Incluso ese máximo retrospectivo quedaría aproximadamente 2,54 pp por debajo de la política estática de las dos propuestas de tamaño. Es un límite empírico de estas cuatro opciones por pool, con este entrenamiento, no una imposibilidad para otras primitivas o búsquedas futuras. Por tanto, la brecha actual no puede resolverse únicamente ordenando mejor el catálogo existente.

## Estado episódico, no memoria general

Panel prefijado de 18 contextos episódicos × cinco brazos. Reset y ocho permutaciones se aplican a P, Q y ambas por separado. Se mide la llamada objetivo, no se diluye su efecto con la llamada de contexto.

| Estado intervenido | Brazos con estado disponible | Caída por reset | Caída media por permutar |
|---|---:|---:|---:|
| P | 60 | 0,156 pp | 0,035 pp |
| Q | 54 | 0,702 pp | 0,806 pp |
| Ambas | 36 | 1,156 pp | 1,103 pp |

Los subconjuntos difieren: estas columnas no se suman ni constituyen una atribución aditiva. P se estableció en un ancla lineal no episódica; no se esperaba que esa etapa enseñase una memoria episódica fuerte. Hay uso causal pequeño en parte de las Q, no una demostración de memoria general, regeneración ni reaprendizaje. A-retención, efecto del estado y precisión B son medidas distintas. El daño en A se informa, pero no se convierte retrospectivamente en veto de la selección B.

Una estratificación descriptiva adicional, no utilizada para elegir modelos ni cambiar gates, da márgenes medios B frente a P de +0,215 pp para candidatas sin estado, +0,271 pp para lectura y +0,635 pp para temporales. Las tres categorías quedan por debajo de sus estáticos. No es una ablación que aísle el efecto del estado: también cambian los programas. El detalle está en `artifacts/heterogeneity.json`.

## Evaluador

Se completaron C0/C1/C2/C3/C4/C10 con tres folds y tres semillas: **54 fits nuevos, 261 acumulados**. Todos terminaron sin fallo numérico. El promedio de las tres semillas propone dos candidatas; la validación interna elige entre ellas y mantener P. La matriz OOF cubre 54 bloques independientes / 1728 pools.

| Modelo | Mejora B frente a tamaño | IC descriptivo 95 % | Diferencia frente a C10 |
|---|---:|---:|---:|
| C0: ridge de recursos | +0,204 pp | [−0,107; +0,541] | −0,124 pp |
| C1: MLP de descriptores | +0,206 pp | [−0,099; +0,540] | −0,121 pp |
| C2: atención con pooling temprano | +0,227 pp | [+0,004; +0,513] | −0,101 pp |
| C3: mensajes sin atención | +0,174 pp | [−0,171; +0,530] | −0,153 pp |
| C4: atención contextual a nodos y función | +0,259 pp | [+0,007; +0,564] | −0,069 pp |
| C10: ridge de todos los descriptores | **+0,328 pp** | **[+0,072; +0,637]** | Referencia |

Todos los promedios por fold son positivos frente a tamaño, pero C10 es el mejor comparador sencillo y C4 no lo supera. C10 sólo mejora al siguiente simple (C1) en +0,121 pp, IC [−0,059; +0,343]. Ningún candidato alcanza el margen prefijado +0,5 pp frente al mejor simple restante. **El gate no se rebaja** y no se gastan los cupos de C5–C9/C11, calibración o reserva buscando una victoria.

El contraste secundario con las mismas propuestas estáticas mantiene la brecha: C10 queda −2,942 pp frente a PARAM y −2,958 pp frente a MAC; C4, −2,967 y −2,976 pp, respectivamente. Cobertura: 1728/1728 pools. Sus precisiones B agregadas son 63,068 % y 62,999 %; la complejidad de mecanismos difiere, así que esa media no resume por sí sola la dificultad de cada tarea.

Frente a mantener P, C10 adquiere +1,458 pp en B y pierde −3,689 pp adicionales en A; C4 adquiere +1,390 pp y pierde −3,245 pp en A. La política principal sólo ordena por B: no se atribuye a estos resultados protección de memoria. El contraste con uniforme es +0,431 pp para C10 y +0,362 pp para C4. Véase `artifacts/policy_audit.json`.

Hay una distinción importante: C4 tiene el menor error absoluto medio de predicción en B/A (1,082 / 2,489 pp), frente a 1,705 / 4,283 pp de C10. Predice mejor los márgenes, pero no elige mejor bajo esta política de dos propuestas y comprobación. Una pérdida supervisada menor no equivale a mayor utilidad de selección.

Intercambiar coherentemente PRE/POST apenas cambia la utilidad: C4 conserva una ventaja natural sobre su versión permutada de +0,020 pp, IC [−0,012; +0,055]. No hay evidencia convincente de beneficio contextual operativo en ese diagnóstico, que además puede alterar la distribución. La primera recomendación C4 sin comprobación mejora +0,215 pp frente al primer candidato de tamaño, IC [−0,128; +0,616]: tampoco acredita selección autónoma fuerte.

Los intervalos se usan para describir desarrollo; tras explorar seis configuraciones no se venden como confirmación ni como comparaciones corregidas por multiplicidad. Las reservas siguen cerradas.

## Conclusión y alcance

La revisión mejora el laboratorio y obtiene una señal más favorable que elegir sólo por capacidad: hay P establecida, observaciones funcionales válidas, un catálogo con oportunidad y modelos aprendidos con mejoras modestas. No demuestra que añadir atención/refinamiento sea superior ni que las primitivas superen los controles estáticos. R2 estudia compatibilidad de piezas dadas, no generación neuronal, RL de crecimiento, homeostasis continua ni generalización a tareas reales nunca vistas.

El resultado aconseja conservar la infraestructura y C10 como referencia de desarrollo, sin promoverlo como solución confirmada. La siguiente hipótesis debería atacar la calidad/diversidad de las candidatas o la alineación entre predicción y decisión; no sumar más reciclajes sobre la misma evidencia. C5–C9/C11 están implementados y probados técnicamente, **no entrenados ni validados científicamente**. Retención, regeneración y nuevas familias siguen pendientes de sus etapas correspondientes.

## Integridad y reproducibilidad

Entorno Mamba existente `ml-repro-pytorch`. Organismos: 12 workers CPU seleccionados por benchmark de duración completa. Evaluador: benchmark técnico con objetivos sintéticos, 39,39 ms/paso CPU y 3,06 ms/paso CUDA; se usa la 5090 con dos ajustes simultáneos. La comparación de velocidad es de ese panel técnico, no una aceleración universal.

35 pruebas de infraestructura/modelos y 22 de equivalencia del ranking pasaron, además de 76 heredadas. Reanudación exacta de organismos en CPU/CUDA, reanudación del evaluador, P congelada fuera del optimizador, neutralidad, máscaras de ausencia, normalización train-only, invariancia a orden/padding, gradientes CUDA y contabilidad concurrente. Los 178118 archivos de R1/N1 y 39281 de la campaña original coinciden con sus manifiestos: cero alteraciones detectadas.

Las incidencias y las correcciones técnicas E1/E2 se detallan en [EXECUTION_NOTES.md](./EXECUTION_NOTES.md). La optimización exacta E2 redujo el tiempo observado de un ajuste C2 de unos 131 a 35 segundos en los siguientes miembros del mismo fold; es una comparación de ejecución descriptiva, no un cambio de objetivo ni de exposición. `bash status.sh` informa progreso y contador de ajustes; `bash learn.sh` reanuda con E1/E2. No se borraron resultados para repetir una semilla ni se abrieron datos reservados.

El ledger registra 2530,5 segundos (42,2 minutos) de sesiones activas de campaña, incluyendo calibración técnica, obtención, diagnósticos y ajustes; el tiempo de implementación, pruebas y auditorías auxiliares se informa aparte y no debe confundirse con tiempo total de trabajo. Sólo se consumieron 54 de los 126 fits máximos previstos. Los 72 restantes no se reasignan a una búsqueda libre. La detención temporal de vLLM se revierte al finalizar el trabajo GPU, sin deshabilitar ni cambiar su servicio.

Fuentes de cifras: `artifacts/development_analysis.json`, `pilot_analysis.json`, `development_establishment_gate.json`, `state_diagnostics.json`, `heterogeneity.json`, `historical_integrity.json`, `learning/initial_analysis.json`, `learning/fit_ledger.json` y `learning/hardware_benchmark.json`.
