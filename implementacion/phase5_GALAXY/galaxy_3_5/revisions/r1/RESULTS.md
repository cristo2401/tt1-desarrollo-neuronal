# GALAXY.3.5-R1 + N1 — Resultados y conclusión

15 de octubre de 2026. Revisión ejecutada; reserva principal cerrada; ningún modelo promovido automáticamente.

**Resultado:** se corrigió el bloqueo de arranque de ramas de memoria, se fortaleció el catálogo y se corrigió un defecto numérico real del evaluador. Los modelos neuronales corregidos muestran una señal exploratoria positiva frente a selección uniforme, pero todavía no acreditan superioridad frente a tamaño ni una ventaja propia de atención o ranking.

## Qué se ejecutó

- 90 raíces independientes en 18 bloques: 24 sin estado, 24 controles de lectura sin escritura y 42 con transporte temporal comprobado mediante reset y permutación. No se entregaron motivos humanos al buscador.
- 96 padres aprendidos; cualificación mínima en A: **90,33%**, por encima del 85% exigido.
- 1152 pools, cuatro streams, dos inicializaciones, dos sitios, seis mecanismos conocidos y dos políticas de estado; **22.016 brazos**, con **cero fallos numéricos** y 22.016 inserciones verificadas como neutrales en salida/estado público. Las parejas NOOP de ambas políticas tienen hashes de pesos exactamente iguales.
- Adaptación de 256 actualizaciones, mediciones a 64/256 y checkpoints cada 16. Los programas tienen entre 0 y 6144 parámetros residentes; receptores de ancho 16. Esto no es todavía crecimiento libre hasta millones de parámetros.
- Cinco configuraciones × tres folds × tres semillas: 45 ajustes iniciales. Tras detectar un bug se hicieron **45 repeticiones correctivas N1**, no nuevas configuraciones. Se conservan ambos conjuntos: **90 ajustes en esta revisión y 207 acumulados de desarrollo**, incluidos los 117 anteriores. La excepción al presupuesto inicial está registrada en [N1](./numerical_correction/PROTOCOL.md); no se disfraza como validación final ni como réplicas independientes.
- Evaluación OOF en **576 pools** con raíces/bloques y streams distintos de los del ajuste. Hay 18 bloques independientes, no miles de réplicas independientes.

La recolección tomó **18 min 22 s**, con 12 procesos CPU. Cada tanda de 45 evaluadores tomó aproximadamente **5 min 35 s**, usando CUDA para las redes. Los artefactos ocupan **menos de 9 GiB**. La calibración medida favoreció CPU para los receptores diminutos; no se cerraron servicios ajenos ni se creó otro entorno: se utilizó `ml-repro-pytorch`.

## 1. La memoria puede arrancar; no significa que ya mejore todo

La política `private` permite preparar estado explícito dentro del episodio con gate cero, conservando exactamente logits y estado público. Tiene coste de cómputo/almacenamiento y **no** se describe como neutralidad interna completa. El modo `strict` reproduce al anterior. Se comprobaron resets, aislamiento, continuación desde checkpoint y reanudación exacta de entrenamiento en CPU/CUDA.

Además del ejemplo técnico sellado, apareció una raíz temporal aleatoria cuya salida con estado vacío es identidad. En sus **16 contextos episódicos**, el gate quedó abierto **16/16** con `private`, frente a **0/16** con `strict`. En los 16 contextos sin episodio quedó cerrado en ambos modos: no hay una segunda llamada de la cual aprender memoria.

Esto prueba que se eliminó el bloqueo mecánico. **No prueba una ganancia general de precisión:** en el selector uniforme, el contraste apareado privado−estricto es **−0,003 puntos porcentuales**, IC descriptivo [−0,026; +0,014].

El panel predefinido de 18 pares por política muestra dependencia causal de estado. En modo privado, la precisión de la segunda llamada pasa de **57,10% natural** a **56,18% al borrar todo el estado** y **55,73% al permutarlo**. Son diferencias medias del panel, no una prueba de conservación entre tareas.

El [diagnóstico complementario de atribución](./ATTRIBUTION_NOTE.md), registrado después del análisis principal y sin entrenar, separó P de Q:

- Q afecta causalmente los logits en **18/18 casos privados**, frente a **17/18 estrictos**.
- Borrar sólo Q reduce en promedio **0,684 puntos** la precisión privada; permutar sólo Q, **0,857 puntos**.
- En el caso concreto de la raíz que antes no arrancaba, Q ya cambia los logits, pero su reset no cambia la precisión del panel. **Activarse, usar memoria y ser útil son tres cosas diferentes.**

## 2. Corrección numérica que cambia la interpretación

La auditoría encontró una columna de entrenamiento exactamente constante con desviación falsa en float32: **4,768e-6** en vez de cero. Eso generaba un valor estandarizado de **1.103.667** al cambiar esa característica en evaluación. El MLP emitía efectos imposibles en **768/2304 candidatos**, llegando a 9790 puntos porcentuales.

N1 usa estadísticas float64 y detección explícita de constantes; la escala de esa columna pasa a 1 y el valor retenido a −5,263. No se recortaron predicciones. Se repitieron todas las configuraciones para mantener una comparación común; tests verifican que entrenamiento, objetivos, splits y semillas no cambiaron.

Después de corregir:

- **Cero predicciones fuera de los límites físicos** en los cinco ensembles evaluados.
- MAE marginal del MLP: **2664,14 → 1,51 puntos**. Esa caída corrige una patología numérica; no es una mejora de miles de puntos de precisión.
- Reproducción de artefactos de inferencia validada. Se añadió un guard que rechaza efectos imposibles en lugar de ocultarlos mediante clipping.
- La auditoría retrospectiva del piloto original no reprodujo este defecto concreto de columnas constantes en sus tres folds; no se alteraron sus archivos ni se reentrenó ese piloto. Esto no equivale a certificar todas sus posibles condiciones OOD.

Los resultados iniciales permanecen en `artifacts/learning/`; los que deben usarse para interpretar los evaluadores de R1 están en **`numerical_correction/artifacts/learning/`**.

## 3. Selección: resultados corregidos

Todos usan el mismo presupuesto: proponer dos Q y elegir frente a P sólo con B interno. Uniforme integra exactamente sus 12 órdenes posibles. Las cifras son diferencias de precisión B en **puntos porcentuales**, a 256 actualizaciones, en los 576 pools OOF.

| Evaluador | Frente a P | Frente a uniforme | Frente a tamaño | MAE del efecto marginal |
|---|---:|---:|---:|---:|
| Ridge base | +1,225 | +0,107 | −0,549 | 2,753 |
| Ridge con señales nuevas | +1,174 | +0,056 | −0,599 | 2,822 |
| Atención + regresión | +1,595 | +0,477 | −0,179 | 1,223 |
| Atención + ranking | +1,629 | +0,511 | −0,145 | 1,286 |
| MLP + ranking | +1,651 | +0,533 | −0,122 | 1,511 |

En estos mismos pools, uniforme gana **+1,118** frente a P y tamaño **+1,774**. Por eso mejorar frente a P, por sí solo, no demuestra que el evaluador aprenda mejor compatibilidad.

Intervalos bootstrap descriptivos agrupados por bloque/stream:

- MLP frente a uniforme: **+0,533 [ +0,081; +1,045 ]**; frente a tamaño: **−0,122 [ −0,503; +0,249 ]**.
- Atención con ranking frente a uniforme: **+0,511 [ +0,021; +1,079 ]**; frente a tamaño: **−0,145 [ −0,667; +0,284 ]**.
- Ranking frente a regresión, misma atención: **+0,034 [ −0,047; +0,134 ]**. La ventaja aparente inicial de +0,394 se redujo después de reparar la normalización: **no queda demostrada una mejora propia del objetivo de ranking**.
- Atención con ranking frente al MLP con ranking: **−0,023 [ −0,322; +0,311 ]**. No hay superioridad acreditada de atención.

Estos intervalos son exploratorios, con varios modelos comparados y sin ajuste por multiplicidad; no son confirmación en reserva.

### Al igualar parámetros

En los nueve bloques con las cuatro Q igualadas en parámetros, atención con ranking obtiene **+0,402 frente a uniforme** y **+0,115 frente a tamaño**. Los intervalos respectivos [−0,049; +0,927] y [−0,404; +0,721] cruzan cero. El MLP queda en +0,231 y −0,056. No se demuestra aún una ventaja robusta independiente de capacidad.

En estos bloques «tamaño» desempata por índice: no puede distinguir por parámetros. Tampoco se presume igualdad completa de MAC, operaciones no MAC o latencia.

### Lo que dicen los controles y A

En el atlas completo, el efecto medio marginal de Q sobre B es +0,498 puntos, pero los pares quedan en promedio **−1,727 frente al control estático de parámetros** y **−1,795 frente al de MAC**. La interacción media es +0,010 puntos y la interacción absoluta media, 0,218: esta campaña ofrece poca interacción media respecto de los efectos individuales y de capacidad. Esto no invalida la expresividad de las primitivas, pero limita lo que se puede concluir sobre compatibilidad composicional aprendida.

La selección del MLP cambia A en **−4,155 puntos frente a P**; atención con ranking, −3,955. A se mide por separado y no se usa como veto. Esta revisión no demuestra retención superior ni repite la tercera corrida de retorno a A; esa responsabilidad no se traslada indebidamente a cada primitiva.

## 4. Coste, integridad y alcance

El MLP tiene **10.595 parámetros por miembro** y atención **48.195**, con tres miembros por ensemble. Inferencia sobre cuatro candidatos, con features/grafos ya preparados: aproximadamente **0,106 ms para MLP**, **2,48 ms para atención** y **0,032 ms para ridge**. Es una medición técnica pequeña, no latencia de despliegue completa.

Las features originales costaron en promedio **13,0 ms por pool** y las ampliadas **48,6 ms**, medidas durante la ejecución CPU concurrente. Las nuevas señales incluyen gradientes y descriptores temporales: no se puede atribuir su efecto exclusivamente al gradiente sin otra ablación.

**244 tests aprobados:** 28 R1, 6 de corrección numérica, 42 del piloto anterior y 168 regresiones de GALAXY.3. Se verificaron intactos los **39.281 archivos** del manifiesto anterior. Los manifiestos y checkpoints nuevos permiten auditar/reanudar sin sobrescribir el trabajo histórico.

Hay un límite adicional de diseño: el índice de fold también separa categorías de P. Cada fold retiene una categoría completa —sin estado, lectura o temporal—. Es cambio estructural, no una partición estratificada IID; no hay fuga, pero no debe confundirse con generalización ordinaria. Los splits se conservaron después de detectar esto. Siguen pendientes familias reales nuevas, calibración, rechazo OOD validado, reparación y organismos con P establecido; no se abre por ello la reserva ni se promueve un servicio.

## Conclusión y siguiente decisión

**Sí se mejoró la fase:** se eliminó una imposibilidad de arranque, se comprobó transporte/uso de memoria, se reforzaron controles y se corrigió un error que podía distorsionar la interpretación del aprendizaje. Hay una señal exploratoria de selección mejor que uniforme.

**No se ha demostrado que atención, ranking o las señales adicionales superen de forma robusta la heurística de tamaño**, ni que estos pares de primitivas superen los controles estáticos. No corresponde declarar cerrada la compatibilidad aprendida ni abrir automáticamente GALAXY.4.

Para otra iteración, la hipótesis más defendible es medir compatibilidad sobre P ya aprendido y contextos con interacciones verificables, con folds estratificados por categoría y capacidad. El MLP corregido y tamaño deben seguir como controles fuertes; no partir de que atención es necesaria. Ésta es una recomendación, **no se ha iniciado otra campaña ni una búsqueda hasta encontrar un ganador**.

Fuentes reproducibles: [análisis causal](./artifacts/analysis.json), [OOF corregido](./numerical_correction/artifacts/learning/results.json), [auditoría numérica](./numerical_correction/artifacts/numeric_safety_audit.json), [memoria](./artifacts/diagnostics/results.json), [atribución](./artifacts/state_attribution/results.json), [integridad inicial](./artifacts/integrity_audit.json), [protocolo R1](./PROTOCOL.md) y [corrección N1](./numerical_correction/PROTOCOL.md).
