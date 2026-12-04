# GALAXY.4 Plan del ADN constructor de parches

Fecha: 23 de octubre de 2026. Estado: **planificación, sin implementación ni entrenamiento autorizado por este documento**.

GALAXY.4 estudiará si un ADN aprendido puede convertir una necesidad observable, un genoma y un receptor en un cambio estructural útil, concreto y reversible. Aprovechará la fábrica de GALAXY.2 y la instrumentación de GALAXY.3 y 3.5, pero no supondrá que sus evaluadores ya son fiables en cualquier contexto.

La recomendación es comenzar con un puente acotado de calidad de candidatos, aprender después a construir parches con ejemplos y finalmente contrastar aprendizaje por recompensa real. No se reinicia GALAXY.2 ni se continúa indefinidamente ajustando el mismo selector. La meta es **conseguir mejores intervenciones por unidad de búsqueda y adaptación**, no que una arquitectura neuronal más compleja gane por definición.

## 1 Qué evidencia utilizamos

| Antecedente | Evidencia y límite | Consecuencia para GALAXY.4 |
| --- | --- | --- |
| GALAXY.1-R2 | Sustrato certificado de tipos, recursos, morfismos, checkpoints y rollback | Reutilizar el núcleo y volver a probar cada adaptador nuevo |
| GALAXY.2 R1.4-R2 | Campeones de caminata: +4,40 pp frente a NOOP y +1,71 pp frente a PARAM; el intervalo de este último comienza en +0,04 pp | Es una fuente prometedora, no una superioridad universal ni una comparación directa ganada frente a los otros buscadores |
| GALAXY.3 revisada | Contrato explícito y consultas sin mutación; utilidad general y autonomía pendientes | Reutilizar contratos e instrumentación, no convertir predicciones en autorización de commit |
| GALAXY.3.5-R2 | Candidatos nuevos aleatorios de 4–8 genes; C10 mejora +0,328 pp sobre tamaño; incluso el mejor retrospectivo de cuatro Q sigue por debajo de la política estática comparada | Investigar calidad y diversidad de propuestas, además de selección |
| GALAXY.3.5-R3 | El nuevo objetivo de decisión no mejora; CNN frente a MLP espacial +0,121 pp con intervalo que incluye cero | No imponer atención, CNN ni esa pérdida como componentes superiores |
| Phase 4.87 | Transferencia condicionada por familia y guardia de soporte | Recuperar la práctica de validar transferencia; no importar pesos RL con acciones y observaciones incompatibles |

Los resultados de GALAXY.2 y 3.5 cambian de catálogo, receptor y protocolo: sus porcentajes no forman una competición directa. Todos los resultados históricos inspeccionados son desarrollo para esta investigación. La pérdida de A, el uso causal de estado y la precisión de B seguirán siendo magnitudes distintas.

Fuentes: [certificación](../galaxy_1/docs/R2_PROTOCOL.md), [fábrica](../galaxy_2/docs/R1_4_R2_RESULTS.md), [compatibilidad vigente](../galaxy_3/CURRENT.md), [R2](../galaxy_3_5/revisions/r2/RESULTS.md), [R3](../galaxy_3_5/revisions/r3/RESULTS.md) y [transferencia anterior](../../phase4_87/README.md).

### Apertura exploratoria y obligaciones pendientes

Planificar GALAXY.4 no aprueba retrospectivamente ningún gate. Siguen separados: atribución a MAP, Gate U, factorial estructura por regla de actualización, validaciones externas y superioridad pendiente de los evaluadores. AdamW permanece fijo en el experimento estructural.

La implementación futura necesitará un manifiesto propio de apertura exploratoria, con dependencias y limitaciones. Si se desea cambiar el alcance de un gate histórico, se requerirá una enmienda explícita; ningún script nuevo lo convertirá artificialmente en aprobado. Esta etapa no autoriza GALAXY.5 ni la Phase 6 del proyecto general.

## 2 Preguntas e hipótesis

La pregunta principal será: **¿el ADN construye una intervención más útil que la mejor estrategia sencilla o de búsqueda no neuronal, con información y presupuesto comparables?**

Separaremos cuatro hipótesis para poder interpretar un resultado mixto:

1. **Material útil:** la búsqueda de GALAXY.2 produce oportunidades reproducibles en receptores con una P establecida, no sólo en el escenario antiguo.
2. **Construcción contextual:** aprender pieza, edición y sitio supera reutilizar siempre una pieza global o elegir por capacidad.
3. **Aprendizaje por experiencia:** ajustar el ADN con resultados reales mejora su versión supervisada congelada con igual exposición a nuevos experimentos.
4. **Acumulación en el genoma:** una priorización estructural aprendida entre tareas reduce el coste de adaptación en tareas nuevas frente al mismo ADN sin esa información.

La cuarta hipótesis no equivale todavía a evolución poblacional, herencia biológica ni aprendizaje continuo estable de todos los niveles.

## 3 Arquitectura y responsabilidades

El ciclo inicial será:

`necesidad observable + receptor + genoma congelado → ADN → parche → verificación → gemelos en sombra → aceptación interna o rollback → auditoría exterior`

| Componente | Responsabilidad inicial | Qué permanece fuera |
| --- | --- | --- |
| Fábrica | Buscar programas y generar ejemplos, incluidos fallos y no campeones | Generador neuronal libre no auditado |
| Genoma lento | Prior aprendido sobre composiciones y decisiones reutilizables, con procedencia | Reescribirse durante cada adaptación o absorber etiquetas reservadas |
| ADN | Elegir NOOP o construir una Q, sus conexiones legales y sitio | Controlar una vida completa de crecimiento y poda |
| Compatibilidad | Ofrecer descriptores y predicciones con dominio y disponibilidad | Decidir seguridad por sí sola o proporcionar recompensas ficticias |
| Fenotipo | Aprender pesos en el horizonte prefijado tras inserción neutral | Modificar simultáneamente gramática, ADN y genoma |
| Verificador y supervisor | Comprobar restricciones y ejecutar el protocolo en sombra | Aprender una política homeostática completa |

Se distingue el `ProgramGenome` existente, que codifica una pieza, del **genoma lento del organismo**, que contendrá reglas o priors reutilizables. Compartir la palabra genoma no significa que ya exista una red aprendida con ambas funciones.

### Genoma lento inicial

La primera representación combinará un inventario versionado de programas verificables con un pequeño prior aprendido de operaciones, conexiones y elecciones de sitio. El prior se ajustará sólo con bloques de entrenamiento y quedará congelado durante la adaptación de cada organismo. No contendrá una tabla indexada por el nombre secreto de la tarea.

Para esta primera versión, ese prior será una distribución estimada de frecuencias y utilidad observada, con suavizado prefijado, no otra red genética entrenada por separado. Se calculará de nuevo dentro de cada fold sin consultar sus etiquetas retenidas. Así se puede comprobar si aporta conocimiento acumulado sin añadir un nivel neuronal todavía sin presupuesto. Una representación genética neuronal será una hipótesis posterior, no una capacidad atribuida a esta tabla.

En el núcleo de GALAXY.4 se conservarán los programas y sus expansiones, sin convertir automáticamente cada campeón en una nueva primitiva. La creación de macros y la consolidación entre rondas requerirán una extensión con equivalencia comprobada y evaluación propia. Se mantiene así la escala lenta sin adelantar toda GALAXY.5.

## 4 Alcance del parche inicial

La versión inicial permitirá **NOOP o ADD_Q en paralelo a una P aprendida**, conservando el receptor y los contratos de GALAXY.3.5-R2. El ADN construirá Q reutilizando un programa o realizando ediciones tipadas acotadas sobre él. No bastará con devolver el índice de un candidato preexistente: se registrarán ediciones y hashes resultantes para distinguir selección de construcción.

Propuesta inicial del espacio de acciones:

- Elegir un programa de una biblioteca de entrenamiento congelada, o una raíz tipada nueva bajo la misma gramática.
- Aplicar entre cero y dos ediciones: insertar, eliminar, sustituir un gen o cambiar un atributo legal; un programa final vacío es inválido.
- Elegir PRE_BODY o POST_BODY y conexiones que ya pueda representar la gramática certificada.
- Mantener un máximo de 16 genes, el límite existente; comparar explícitamente con el subconjunto anterior de 4–8 genes.
- Usar estado privado con presupuesto explícito, sin escribir arbitrariamente en el estado de P.
- Dejar fijos gate neutral inicial, régimen de plasticidad, optimizador y calendario. No aprender a la vez tasa de aprendizaje, duración y arquitectura.

No se añaden plantillas humanas de CNN, LSTM, ResNet o atención. La gramática actual ya contiene sesgos de construcción, incluidos genes que expanden interacciones; no se presentará como un lenguaje sin sesgos. Los programas humanos sellados permanecen fuera del buscador y de sus datos de entrenamiento.

El límite de dos ediciones se refiere a **una propuesta directa sin resultados intermedios**, no a un bucle de evaluación y reparación. Revisar un parche después de consultar su compatibilidad pertenece a GALAXY.4.5.

### Contrato de datos propuesto

Cada `PatchProposal` deberá identificar:

- Versión de esquema y física; hash del padre y del genoma lento.
- Observaciones disponibles antes de decidir, perfil de necesidad y límites.
- Acción, programa fuente si existe, trayectoria de ediciones, IR final, sitio y mapa de puertos.
- Política de inicialización, gate y estado; semilla de pieza y adaptador.
- Parámetros, MAC lógicos, operaciones no MAC, activaciones y estado certificados.
- Identidad de política, probabilidad de la trayectoria muestreada, incertidumbre disponible y motivo de NOOP.
- Presupuesto de probes, adaptación y comprobación; precondiciones de commit y referencia de rollback.

Un hash de programa no identifica una intervención completa: cambiar sitio, receptor, pesos, estado, régimen o datos cambia el tratamiento y la clave de caché.

## 5 Primer bloque y puente con GALAXY.2

Se creará una extensión independiente dentro de `galaxy_4`, utilizando la fábrica como dependencia de sólo lectura. El objetivo es trasladar la búsqueda al escenario actual y obtener ejemplos para el ADN, no repetir una campaña histórica hasta conseguir un número positivo.

### Catálogo y búsqueda

Comparar muestreo uniforme tipado, caminata de mutaciones y MAP-Elites con el mismo presupuesto. La caminata no tendrá privilegio retrospectivo. Los campeones históricos servirán en un brazo separado de transferencia de estructuras conocidas, con pesos y streams nuevos; ese brazo no contará como redescubrimiento ni generalización a programas desconocidos.

Cada método recibirá inicialmente 32 intentos por bloque de búsqueda, con entrenamiento corto de 64 updates y cuatro continuaciones hasta 256 updates. Tres continuaciones se decidirán por la regla interna congelada y una se sorteará entre candidatas no promovidas válidas. Registrar todos los intentos, rechazos y costes. Invalidar o duplicar consume el intento; no se remuestrea gratis hasta llenar el cupo.

El ADN nunca recibirá etiquetas de prueba final como ejemplo de qué construir. Se conservarán programas buenos, mediocres, dañinos, inertes y rechazados, con máscaras de lo medido. No se inventará una recompensa numérica para un programa que nunca pudo ejecutarse.

Los rechazos de contrato sí podrán recibir una penalización de invalidez fijada para entrenar la política, registrada separadamente de la precisión B no observada. La colección no los convertirá en ejemplos de una precisión supuestamente medida.

### Diseño inicial acotado

Propuesta de desarrollo: 36 bloques independientes, organizados en tres layouts, dos regímenes de capacidad y seis linajes raíz por combinación. Las categorías de P se balancearán dentro de cada combinación. Comenzar por 12 bloques prefijados, con cobertura global de categorías, y ampliar sólo tras el control técnico y de oportunidad.

Por bloque, buscar sobre un contexto de descubrimiento y trasladar un campeón y un no campeón por método a ocho contextos nuevos: dos mecanismos del layout, dos inicializaciones y dos sitios. Así se evalúan hasta seis Q por contexto, no sólo la ganadora en su tarea original. El programa fuente y sus descendientes permanecen en una única partición.

El máximo de esta matriz es:

- 3456 intentos cortos de búsqueda y 432 continuaciones largas, incluidas en esos intentos.
- 288 contextos de transferencia y sus establecimientos A.
- Hasta 5472 brazos B: por contexto, mantener P, seis Q, seis controles PARAM y seis MAC.

Son máximos, no observaciones independientes ni promesas de cobertura. Controles idénticos se comparten; candidatos inviables y controles no disponibles se conservan con su motivo. La búsqueda y la auditoría exhaustiva tienen costes separados del uso operativo de una política.

### Decisión al terminar el puente

Medir calidad transferida, dispersión entre piezas, repetibilidad entre inicializaciones, preferencias por sitio y mecanismos, además de la brecha frente a estáticos. El máximo retrospectivo exterior será sólo un diagnóstico optimista.

Como criterio exploratorio propuesto para escalar el ADN, una recomendación cruzada entre inicializaciones deberá ofrecer al menos +0,5 pp sobre la mejor regla simple fijada, con signo positivo en dos de los tres layouts y cobertura de pares completos de al menos 80 %. La recomendación cruzada es un instrumento del auditor, no un selector desplegable. Se publicará sensibilidad por linaje y no se escogerán los layouts favorables después del resultado.

Si no hay oportunidad reproducible, se detiene el aprendizaje del ADN de esta campaña y se informa si el límite parece de búsqueda, capacidad, entrenamiento o medición. Si hay oportunidad aunque los estáticos sigan delante, puede estudiarse eficiencia de construcción sin afirmar superioridad arquitectónica. Este criterio de +0,5 pp no reemplaza gates históricos de otras fases.

## 6 Aprendizaje del ADN

### Primera etapa supervisada

Usar trayectorias de la fábrica de entrenamiento para aprender decisiones y ediciones válidas. El ejemplo contiene contexto anterior a decidir, programa fuente, parche, resultado real y coste. La imitación se apoyará en propuestas útiles verificadas y en NOOP cuando corresponda; las propuestas dañinas alimentarán predicción de efectos o preferencias, no una orden de copiarlas. No se aprenderá sólo del campeón de cada tarea.

Comparar dos constructores con el mismo espacio de acciones:

1. Un encoder MLP de descriptores y un decodificador pequeño de decisiones tipadas.
2. Un encoder de grafo del programa y receptor, con el mismo decodificador y presupuesto aproximado de capacidad.

En ambos, el decodificador produce una secuencia acotada de decisiones con máscaras de legalidad. Una implementación inicial recurrente pequeña es suficiente como hipótesis; atención no es obligatoria. Propuesta de máximo: 250000 parámetros entrenables por miembro. Publicar diferencias de capacidad y coste, sin rellenar con pesos inactivos.

Las observaciones funcionales de una Q completa sólo existen después de construirla. No se alimentará al primer paso del generador con probes de una candidata futura. El contexto inicial viene del receptor y la necesidad; un programa recuperado sí puede aportar su estructura antes de editarlo.

### Segunda etapa con recompensa real

El primer problema será un **bandit contextual estructurado**: observar un receptor, proponer una intervención y recibir el resultado de una adaptación acotada. La emisión de tokens no equivale a una vida de decisiones homeostáticas de horizonte largo.

Propuesta inicial: ajuste de política on-policy con baseline de contexto, comenzando desde el constructor supervisado. La recompensa se obtiene de candidato y NOOP en gemelos; la predicción de compatibilidad puede ayudar a priorizar pruebas, pero no sustituye el resultado real. Mantener una regularización hacia la política inicial y un presupuesto de exploración explícitos, fijados antes de esa etapa. No introducir PPO, SAC o un crítico más grande sólo por su nombre.

El perfil principal optimiza mejora de B a presupuesto de recursos y adaptación fijado. El coste se controla primero mediante límites duros y se informa por separado; no esconder una precisión peor dentro de una suma arbitraria de unidades. Un perfil secundario de conservación podrá usar una restricción sobre daño en A, calibrada antes de su evaluación. No se exige ese perfil a todas las primitivas ni se mezcla su resultado con adquisición.

La política supervisada congelada, una actualización supervisada con el mismo nuevo conjunto de datos y el ajuste por recompensa compartirán el presupuesto de ejemplos adicionales. Esta comparación es necesaria para distinguir el efecto de RL de disponer simplemente de más experiencias. La actualización supervisada adicional se ejecutará sólo si hay cupo explícito de ajustes; en caso contrario no se atribuirá causalmente una ventaja al algoritmo RL.

Registrar máscaras, distribución normalizada, tokens y logprobabilidad de cada trayectoria. Rechazos, NOOP y fallos consumen presupuesto. Las probabilidades históricas incompletas no se usarán para estimadores de importancia que requieren propensiones conocidas. La probabilidad de una trayectoria no se presentará como la de un programa canónico cuando varias trayectorias puedan producirlo.

Un 20 % propuesto de episodios de obtención explorará con una política tipada independiente, auditando también candidatos no favorecidos. Esos episodios alimentarán el atlas o supervisión; no se mezclarán como si fueran muestras on-policy del ADN. La fracción se congelará antes de observar recompensas nuevas.

### Currículo y genoma

Orden propuesto: validez y neutralidad, colocación de piezas conocidas, ediciones locales, transferencia de composición y pruebas de estado. Las cuotas por layout y categoría se fijan antes de medir utilidad. No se eliminan tareas difíciles del informe ni se entrenan exclusivamente las que ya salen bien.

Dentro de cada ronda se congela el genoma lento mientras aprende el ADN; durante adaptación del fenotipo se congelan ambos. Si una segunda ronda de consolidación se autoriza, sólo utilizará evidencia de entrenamiento, conservará la versión anterior y se comparará con ella sobre nuevas tareas. El núcleo inicial probará el valor del prior mediante una ablación sin genoma aprendido; la mejora continua de todos los niveles queda para GALAXY.5.

## 7 Cómo reutilizar compatibilidad sin extrapolar su contrato

La interfaz de GALAXY.3-R3 sirve V1/R1 bajo carriers, sitios y régimen específicos. No acepta automáticamente P aprendida más Q, edición de programas ni toda la variedad de estados de GALAXY.4. C10 y C4 de GALAXY.3.5 son referencias de desarrollo, no servicios confirmados para despliegue.

Se necesita un adaptador nuevo y probado que preserve P y sus pesos, extraiga observaciones predecisión y declare el dominio. Reutilizará normalización N1, máscaras de ausencia y contadores. Reentrenar o recalibrar cualquier predictor exige su partición y presupuesto, no una llamada a pesos históricos con entradas diferentes.

El núcleo empezará sin confiar en un veto aprendido de compatibilidad: verificación dura, límites y prueba real en sombra. Si se ensaya un filtro predictivo, será una ablación con su coste, tasa de rechazo, cobertura y evaluación aleatoria de rechazos. Fuera de soporte devolverá no disponible o NOOP según el contrato, no una confianza numérica inventada.

Probes iniciales: hasta 64 ejemplos distintos de A y 64 de B, conservando episodios, sin actualizaciones del receptor. Se adaptarán los medidores de R2 al número real de propuestas; no se multiplicará silenciosamente su límite al generar más piezas. Las predicciones, normalizadores y embeddings de cada fold sólo usarán su entrenamiento.

## 8 Experimento causal y controles

### Unidad experimental

El receptor aprende A con P instalada antes de recibir Q. Se conserva el umbral inicial A_qual de 0,85 y la prueba de uso de P, con fallos registrados sin sustitución. Los mecanismos de cualificación no inspeccionan B futura. El principal mantiene ancho 16, P plástica, composición paralela y semántica privada del estado; otras anchuras o topologías requerirán un dominio nuevo.

Cada intervención parte del mismo checkpoint completo, datos, orden, RNG y política de optimizador que su NOOP. Se usa AdamW fijo y 256 updates de B, con 64 como horizonte secundario. Las características nuevas que alteren el tratamiento deben figurar en el manifiesto.

### Comparaciones obligatorias

| Control | Pregunta que responde |
| --- | --- |
| Mantener P con la misma adaptación B | ¿Conviene modificar estructura? |
| Uniforme tipado y elección por tamaño | ¿Se gana a decisiones sencillas? |
| Mejor programa o parche global de entrenamiento | ¿Aporta elegir según contexto? |
| C10 sobre propuestas comunes, reajustado sólo con entrenamiento | ¿Hace falta construcción aprendida o basta un ranking simple? |
| Caminata y MAP con igual presupuesto | ¿Aprender propuestas mejora la búsqueda no neuronal? |
| ADN sólo recupera, sin ediciones | ¿La ganancia procede de construir y no sólo seleccionar? |
| ADN supervisado y actualización supervisada con datos adicionales | ¿Aporta el ajuste por recompensa más que datos nuevos? |
| ADN sin prior de genoma aprendido | ¿Hay conocimiento reutilizable más allá del receptor actual? |
| Estáticos PARAM y MAC que sustituyen sólo Q | ¿La ventaja excede una ampliación convencional comparable? |

No todas las ablaciones requieren un nuevo ajuste, pero una ablación sólo en inferencia puede quedar fuera de distribución; se etiquetará como diagnóstico, no como aislamiento causal definitivo. Para la afirmación sobre genoma se reservará un ajuste sin prior desde el inicio.

Habrá dos paneles distintos. En **catálogo común**, todas las políticas ven las mismas opciones y se mide selección. En **construcción abierta acotada**, cada método construye con la misma gramática y límites; se mide el sistema completo. Mezclar ambos impediría saber si mejoró el catálogo o el selector.

La política principal dispone de una propuesta por decisión y posibilidad de NOOP, con comprobación interna idéntica en todos los métodos. Se informa además el valor de la propuesta antes de ese filtro. Un panel secundario de dos propuestas permite enlazar con R2, pero no se mezcla con el principal. Buscar treinta y dos opciones no se comparará como si costara lo mismo que proponer una.

En el panel de una propuesta, las fuentes evolutivas usarán sus archivos de entrenamiento congelados y una regla de propuesta fijada; se etiquetarán como reutilización de búsqueda previa, no como una búsqueda online completa. La comparación con caminata o MAP que evalúan y actualizan su archivo online se hará en el panel de coste común, con todos sus intentos contabilizados. Superar la primera referencia no demuestra superar la segunda.

### Medir coste de verdad

Publicar por separado coste de investigación, entrenamiento del ADN y uso por decisión. Incluir búsqueda del profesor, intentos fallidos, features, modelo, compilación, adaptaciones, NOOP, validación, estado y caché. No confundir MAC lógico con FLOPs de entrenamiento o tiempo.

El contraste principal igualará exposición y presupuesto de adaptación; la frontera calidad frente a tiempo completo será secundaria y medida. Para afirmar ahorro, debe existir una comparación ejecutada a un techo de coste común, no sólo menos llamadas nominales. Presentar coste de arranque y curva de amortización del ADN sobre un número prefijado de decisiones. Una caché compartida ahorra trabajo físico, no convierte los brazos compartidos en réplicas independientes ni regala presupuesto a una política.

## 9 Datos y prevención de fuga

Separar desarrollo, calibración y confirmación. Las reservas antiguas permanecen cerradas; no se consumen para decidir el diseño nuevo. El atlas histórico se puede usar para preentrenamiento documentado, nunca como test virgen.

Construir particiones por genealogía de programas fuente, raíces de búsqueda, genoma, checkpoint padre y streams. Una mutación casi idéntica no será un ejemplo independiente por tener otro hash. Los normalizadores, priors y reglas de recuperación se ajustan sólo con entrenamiento.

Habrá dos afirmaciones diferentes:

- **Transferencia de piezas conocidas:** se permiten programas aprendidos en entrenamiento, pero se evalúan nuevos receptores y datos. No se llama generalización a programas desconocidos.
- **Generalización estructural:** se reservan raíces y descendientes para diagnóstico del evaluador, o se mide construcción nueva bajo una política congelada. Recombinar piezas conocidas es novedad composicional, no necesariamente un linaje totalmente independiente.

Para la evaluación prospectiva del ADN, la política, biblioteca y genoma quedan congelados antes de producir resultados reservados. El fenotipo sí se adapta durante los 256 updates previstos. Las etiquetas exteriores nunca eligen parches, expertos, semillas, epochs, umbrales ni el momento de parar.

La gramática de SET, SEQUENCE y GRID aporta diversidad mecanística, no validación en texto real, imágenes naturales o RL ambiental. Esas modalidades se incorporarán sólo después del resultado principal, con adaptadores comunes para todos los métodos y protocolo separado. Que el ADN use bandits no significa que el fenotipo haya aprendido un videojuego.

## 10 Retención y las tres corridas

La adquisición será el objetivo principal; conservación y memoria se estudiarán sin exigirlas por definición a cada pieza. En un panel prefijado de hasta 18 bloques se ejecutará:

1. **Aprendizaje:** establecer A, implantar o no Q, adaptar B y guardar la historia completa.
2. **Inferencia congelada:** evaluar A y B sin actualizar pesos, junto con intervenciones de estado cuando proceda.
3. **Reaprendizaje:** volver a A con calendario fijo y medir pasos, ejemplos, AUC y tiempo para recuperar el umbral previo.

Cada comparación utilizará el mismo historial pertinente. Un scratch sin exposición previa es una referencia informativa, pero no demuestra ahorro de cómputo total si se omite el entrenamiento histórico. Se reportarán tanto costes incrementales como acumulados, y los no recuperados como censurados al final del horizonte.

El diagnóstico de memoria aplicará reset, permutación entre episodios y ablación de lecturas o escrituras sobre clones idénticos, distinguiendo efecto funcional de beneficio en precisión. Una P entrenada sólo en un ancla lineal no acreditará memoria episódica aprendida.

Para conservación conjunta se incorporará un panel con contexto de tarea o cabezales controlados, idénticos para todos los brazos. El brazo heredado sin esa información seguirá como diagnóstico de ambigüedad, no como requisito de dominar etiquetas contradictorias. Este panel no se mezclará con la adquisición principal ni servirá para rescatarla.

## 11 Criterios de decisión y análisis

Estos umbrales son propuestas del plan; se congelarán antes de cada colección relevante, nunca después de conocer sus resultados.

| Puerta | Condición propuesta | Si no se cumple |
| --- | --- | --- |
| Integridad | Tipos, límites, causalidad, neutralidad, rollback y reanudación sin fallos en la batería fijada | Corregir infraestructura antes de obtener datos científicos |
| Viabilidad del puente | Al menos 80 % de padres cualificados, cobertura y oportunidad cruzada descritas en la sección 5 | No escalar el ADN; publicar diagnóstico de material y medición |
| Desarrollo del ADN | Al menos +0,5 pp frente al comparador principal fuerte a presupuesto comparable; signo positivo en al menos dos layouts y mejora no explicada sólo por capacidad | Conservar alternativa sencilla; no añadir variantes de rescate |
| Confirmación | Un candidato y comparador congelados; diferencia principal con IC 95 % inferior mayor que cero y estimación al menos +0,5 pp | Resultado negativo o inconcluso, sin cambiar el criterio |
| Integración | Utilidad confirmada en el dominio declarado, coste aceptable, NOOP verificable y riesgo medido | No presentar ADN autónomo ni cerrar GALAXY.5 |

El comparador principal será el mejor método no neuronal o simple escogido en desarrollo bajo el presupuesto común y congelado antes de confirmar. Los estáticos se mantendrán como contraste separado obligatorio: ganar a la búsqueda no equivale a superar arquitecturas estáticas.

Una ruta de eficiencia podría demostrar igual calidad con menos coste, pero requerirá margen de no inferioridad y techo de coste preregistrados como contraste independiente. No será una salida alternativa escogida después de fallar precisión. El perfil de conservación tampoco podrá cambiar retrospectivamente el objetivo principal.

Propuesta de reserva nueva: 18 bloques para calibración cuando se use incertidumbre y entre 36 y 72 bloques para confirmación. El N definitivo se decide con varianza de desarrollo y objetivo de precisión antes de abrir la reserva. Si no se espera un intervalo suficientemente informativo dentro del presupuesto, la fase termina en exploración y se propone un estudio posterior; no se aumenta N mirando significación.

Remuestrear por linajes o componentes de dependencia, conservando mecanismos, sitios e inicializaciones como medidas repetidas. Usar ponderación por layout fijada y sensibilidad por familia. Las semillas de ajuste del ADN no multiplican el número de organismos independientes. El contraste principal será único; las afirmaciones confirmatorias adicionales tendrán corrección por multiplicidad o quedarán descriptivas.

Si se sirve incertidumbre, calibrarla en datos nuevos para el dominio y la política seleccionada, publicando cobertura, anchura, abstención y errores entre aceptados. Pocas familias o alarma OOD no garantizan seguridad fuera de distribución. NOOP se auditará con casos donde no modificar sea razonable; abstenerse siempre no cuenta como éxito.

## 12 Pruebas técnicas y entregables

Antes del primer experimento nuevo:

- Verificar dependencias congeladas y aislamiento de programas humanos sellados.
- Comprobar inserción Q neutral sobre P aprendida, tanto en logits como en estado público.
- Probar llegada de gradiente a la rama tras el arranque previsto; no confundir neutralidad con rama permanentemente inerte.
- Comprobar rollback de estructura, pesos, optimizador, RNG, cursores y estado; ausencia de aliases mutables.
- Validar causalidad de estados, recursos, máscaras de acciones y probabilidades de muestreo.
- Probar que los probes no modifican el receptor, incluso al fallar.
- Rechazar NaN, Inf y efectos físicamente imposibles; normalización sólo con entrenamiento.
- Comprobar ausencia de fuga por IDs, hashes, nombres de tarea, índices de candidato y paneles exteriores.
- Probar reanudación, caché completa, deduplicación de controles y contabilidad concurrente.
- Registrar diferencias CPU/CUDA y garantizar continuidad en el mismo backend, sin prometer identidad entre dispositivos.

Organización prevista, todavía sin código:

| Módulo | Entrega |
| --- | --- |
| `contracts` y `patches` | NeedContext, GenomeSnapshot, PatchProposal y transacciones |
| `factory_bridge` y `splits` | Búsqueda acotada, catálogo contextual y genealogía |
| `teacher_data` y `genome` | Ejemplos auditados y prior lento versionado |
| `dna` y `learning` | Constructor supervisado y ajuste contextual por recompensa |
| `compatibility_adapter` | Observaciones nuevas bajo contrato, con disponibilidad explícita |
| `twins` y `controls` | Auditoría causal y referencias comparables |
| `analysis` y `calibration` | Contrastes, costes, riesgo e incertidumbre |
| `checkpoint` y `cli` | Preparar, probar, ejecutar, pausar, reanudar, verificar e informar |

Entregar protocolo y configuración congelados, código, pruebas, propuestas registradas antes de evaluar, atlas ampliado, manifiestos, checkpoints, ledger de recursos y resultados positivos y negativos. La reserva no tendrá una ruta de apertura automática desde el entrenamiento.

## 13 Presupuesto y equipo

Mantener Mamba `ml-repro-pytorch`, sin crear otro entorno por comodidad. Comparar CPU con 4, 8 y 12 trabajadores y RTX 5090 con uno o dos trabajos en un benchmark técnico que no elija por precisión. La experiencia previa favoreció CPU para organismos pequeños y GPU para evaluadores; se medirá de nuevo para el generador.

Propuesta de máximo de **52 ajustes nuevos**:

- 18 supervisados: dos encoders, tres folds y tres semillas.
- 9 ajustes por recompensa de la arquitectura elegida.
- 9 actualizaciones supervisadas con el mismo nuevo presupuesto de experiencias.
- 9 ajustes de la ablación sin genoma aprendido.
- 3 ajustes de C10, uno por fold.
- Hasta 4 refits finales: tres miembros del ADN y un comparador aprendido si corresponde.

Son 48 ajustes de desarrollo más cuatro finales; incluyen las etapas condicionales, no una obligación de ejecutarlas. Un ajuste fallido cuenta; reanudar el mismo no crea otro. No se reasignan cupos no usados a variantes nuevas. Los 306 ajustes previos de GALAXY.3.5 hasta R3 permanecen visibles como historial, no como todos los ajustes del proyecto.

El presupuesto de organismos para obtener recompensas adicionales y el panel de tres corridas se fijará con el benchmark antes de iniciar esa etapa. No queda implícito dentro del número de fits del ADN. Se registrarán por separado establecimientos A, búsquedas cortas, continuaciones B y reaprendizajes.

Antes de implementar deberán convertirse en configuración ejecutable cuatro decisiones pendientes: número de episodios adicionales por ajuste, suavizado del prior genómico, coeficientes del objetivo de política y techo de coste del panel de búsqueda online. Se fijarán con desarrollo y calibración técnica antes de sus resultados nuevos. Este plan no es todavía un protocolo numérico congelado.

Techos propuestos: ocho horas activas para exploración completa y hasta cuatro adicionales para una confirmación que cumpla precisión y recursos, con 50 GiB nuevos. Son límites de campaña, no una estimación de duración ni tiempo de ingeniería. Antes de cada etapa se publicará un cálculo con throughput medido; si no cabe, se reducirá el alcance antes de producir sus resultados o se pedirá una decisión de presupuesto.

Reservar al menos 6 GiB de VRAM, 12 GiB de RAM y 30 GiB libres de disco además de lo requerido por los artefactos. Llenar la VRAM no es el objetivo. No detener vLLM ni otros servicios por este plan; cualquier interrupción futura requiere autorización vigente y restauración verificada.

Checkpoints atómicos cada 16 updates del organismo y cada época o lote de actualización del ADN, con dos generaciones. Sesiones de hasta dos horas, reanudables; el modo de todo el día sólo encadenará sesiones si se solicita. Ante apagado se recupera el último checkpoint, sin sustituir semillas ni perder resultados terminados. No se instala autoarranque ni monitor ahora.

## 14 Relación con GALAXY.4.5 y GALAXY.5

GALAXY.4 entrega propuestas directas. GALAXY.4.5 estudiará el ciclo acotado de propuesta, evaluación y revisión, cambiando ubicación, conexiones o estado dentro de contratos. Se comparará con varias propuestas independientes bajo igual presupuesto total; así no se atribuirá al refinamiento una ventaja causada por más intentos.

La inspiración de combinar representaciones y reciclar propuestas de AlphaFold permanece como hipótesis de diseño para esa extensión, no como equivalencia entre proteínas y programas ni como garantía de mejora. [AlphaFold2](https://www.nature.com/articles/s41586-021-03819-2) estudia otro problema y otra supervisión.

GALAXY.5 integrará lo que haya demostrado utilidad: decisiones repetidas, competencia entre ramas, aislamiento, consolidación y poda. Antes de esa integración debe existir al menos una política de construcción útil dentro de un dominio declarado, con fallback seguro y costes conocidos. Si sólo funciona una búsqueda sencilla, se puede conservar como referencia experimental, pero no afirmar que el ADN neuronal ya aprendió desarrollo continuo.

## 15 Orden de trabajo y conclusión esperada

1. Registrar apertura exploratoria, inventario de dependencias y presupuesto; mantener intactos los históricos.
2. Implementar y probar contrato de parche, adaptador de receptor y medidores.
3. Ejecutar el puente pequeño de fábrica y comprobar oportunidad antes de escalar.
4. Completar los datos de desarrollo autorizados y aprender el constructor supervisado.
5. Si existe señal útil, contrastar ajuste por recompensa y actualización supervisada con igual experiencia.
6. Medir el aporte del genoma, NOOP, construcción frente a recuperación y las tres corridas del panel prefijado.
7. Congelar un candidato, comparador, precisión y costes; confirmar una vez si corresponde.
8. Decidir adoptar, simplificar o detener. Diseñar después GALAXY.4.5 sin modificar este resultado.

Un resultado positivo dirá que el ADN aprende a producir intervenciones útiles o más eficientes bajo límites concretos. No probará arquitectura universal, memoria permanente ni que siempre deba crecer. Un resultado mixto puede justificar conservar la fábrica y el constructor supervisado sin RL; uno negativo puede localizar el límite antes de integrar un controlador más complejo.

## 16 Referencias metodológicas

- [AutoML-Zero](https://proceedings.mlr.press/v119/real20a.html): precedente de búsqueda evolutiva sobre operaciones elementales; apoya mantener una fábrica no neuronal como referencia, no predice el resultado de GALAXY.
- [DreamCoder](https://arxiv.org/abs/2006.08381): aprendizaje de bibliotecas y guía neuronal de búsqueda; inspira separar descubrimiento, reutilización y consolidación. No se traslada aquí su sistema completo.
- [A Contextual Bandit Bake-off](https://arxiv.org/abs/1802.04064): comparación empírica de métodos contextuales y referencias sencillas; motiva evaluar el aprendizaje por recompensa contra alternativas simples.
- [Network Morphism](https://proceedings.mlr.press/v48/wei16.html): preservación funcional durante cambios de arquitectura; se aplica mediante los contratos y pruebas propios, no como promesa de ausencia de olvido después de entrenar.
- [Acuerdo multiescala de GALAXY](../CONTINUAL_DEVELOPMENT_NORTH_STAR.md): mantiene los límites entre compatibilidad, ADN, refinamiento y organismo continuo.

La selección de estos componentes es una propuesta para este proyecto, no una afirmación de que dichos trabajos hayan validado esta combinación.
