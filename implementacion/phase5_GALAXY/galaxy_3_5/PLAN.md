# GALAXY.3.5 Plan de compatibilidad relacional multiescala

15 de octubre de 2026. **Propuesta de investigación; sólo planificación.**

GALAXY.3.5 estudiará si representar las relaciones entre primitivas, módulos y receptor permite
predecir mejor qué piezas conviene combinar. Comparará descriptores sencillos, grafos, atención
y refinamiento acotado. La arquitectura más compleja no será obligatoria ni el resultado esperado.
El primer paso será un piloto causal; la campaña principal dependerá de su señal, precisión y coste.

Este plan desarrolla el [acuerdo multiescala](../CONTINUAL_DEVELOPMENT_NORTH_STAR.md) y la
[sección 8 de GALAXY.3](../galaxy_3/PLAN.md). No cambia protocolos, resultados ni gates congelados.
No autoriza entrenamientos, servicios, descargas ni implementación en este turno.

## 1 Qué aporta esta fase

La pregunta cambia de «¿es buena esta pieza?» a **«¿qué aporta esta pieza en presencia de estas
otras piezas, en este sitio y bajo este régimen de aprendizaje?»**. Se estudiarán tres escalas:

| Escala | Información necesaria | Evidencia buscada |
|---|---|---|
| Dentro del programa | Dependencias reales entre operaciones, parámetros y estado | El grafo aporta más que contar operaciones |
| Entre programas | Composición, complementariedad, redundancia e interferencia | El efecto conjunto no se explica sólo sumando efectos individuales |
| Programa y organismo | Sitio, actividad del receptor, capacidades previas y recursos | La misma pieza cambia de utilidad de forma predecible según el contexto |

La retención A se predice y mide por separado. No se exige que cada primitiva aprenda B sin
perjudicar A. La coordinación de conservación, aislamiento, crecimiento y poda corresponde
principalmente a ADN y homeostasis en GALAXY.4–5.

Quedan fuera: generador neuronal de programas, cambios de DSL, RL del controlador, evolución
del genoma, creación de parches, routing aprendido, poda continua y aprendizaje simultáneo de
todos los niveles. Los modelos humanos sellados no entran como ejemplos ni plantillas.

## 2 Qué aprendemos de GALAXY.3

La [revisión R3](../galaxy_3/revisions/r3/REVIEW.md) dejó una base técnicamente más clara, no un
predictor nuevo ni una superioridad general demostrada. En su comparación retrospectiva común,
R1 obtuvo +0,364 pp frente a NOOP y uniforme esperado +0,263 pp; la diferencia de aproximadamente
+0,102 pp tuvo intervalo descriptivo [−0,002; +0,217] pp. Esa comparación tiene sólo doce linajes,
historias de ajuste diferentes y no constituye una nueva confirmación ciega.

Las consecuencias para esta fase son concretas:

- Aumentar linajes independientes y cruzar las mismas piezas con varios contextos, en vez de
  multiplicar variantes casi idénticas y contar sus filas como réplicas.
- Obtener observaciones de pares. El atlas unipieza no identifica la interacción entre módulos.
- Reentrenar referencias sencillas con los mismos datos nuevos que recibirán los modelos neurales.
- Separar utilidad directa, utilidad después de dos pruebas, calibración y coste completo.
- Medir el margen de mejora disponible y su repetibilidad antes de escalar el predictor.

R3 sigue siendo la referencia contractual para consultas unipieza dentro de su dominio.
V1/R1 se conservan congeladas; R2 sigue siendo un piloto, no un modelo promovido.

## 3 Hipótesis y decisiones

| Hipótesis | Comparación que la pone a prueba | Si no se sostiene |
|---|---|---|
| H1 El grafo físico contiene información útil adicional | Descriptores y MLP frente a paso de mensajes con los mismos datos y probes | Conservar la representación sencilla |
| H2 Hay interacciones predecibles entre piezas | Predictor relacional frente a predictor aditivo y controles factoriales | No afirmar complementariedad aprendida |
| H3 Importa el receptor y el sitio | Modelo completo frente a programa solo y contexto solo; posición con ancho fijo | Limitar la afirmación a calidad de piezas |
| H4 La atención aporta valor | Atención frente a paso de mensajes e interacciones explícitas | No incorporar atención por obligación |
| H5 Refinar representaciones mejora la decisión | 0, 1 y 3 iteraciones frente a controles de cómputo y profundidad | Conservar el modelo sin refinamiento |
| H6 La utilidad se mantiene al encontrar una pieza ya aprendida | Cohorte separada con P instalada, congelada o plástica | Restringir el dominio a coinserción |

La utilidad de selección será el resultado principal. La evidencia de interacción y de cada
componente arquitectónico se informará separadamente: un buen selector no demuestra por sí
solo que su atención aprendió relaciones causales.

## 4 Prerrequisitos técnicos

El [carrier actual](../galaxy_2/revisions/r1_4_r2/galaxy2_r14/core.py) tiene un solo bloque y un
gate. La [interfaz R3](../galaxy_3/revisions/r3/src/galaxy3r3/service.py) rechaza receptores que ya
contengan piezas. Por tanto, la implementación futura necesitará un carrier y un contrato nuevos,
versionados dentro de `galaxy_3_5`; no se ampliará silenciosamente el dominio de R3.

Antes de producir etiquetas se exigirán:

1. Dos instancias verificadas, slots explícitos, gates independientes y namespaces de estado sin
   aliasing. Parámetros compartidos sólo cuando el protocolo lo declare.
2. Neutralidad de salida **y del estado existente**. Un gate cero no basta: el intérprete actual
   puede escribir estado aunque su contribución a la salida esté anulada. Se especificará el
   estado inicial del slot nuevo y la política de commit; los probes de una rama cerrada no
   modificarán el estado externo. Se comprobará que el gate puede abrirse mediante aprendizaje.
3. Rollback exacto y checkpoints de estructura, topología, pesos, gates, buffers, estados,
   optimizador, modos, RNG, streams de datos y paso dentro del episodio.
4. Recuperación tras una interrupción en cualquier punto del episodio: restaurar un checkpoint
   atómico anterior al update y reproducir el episodio completo, obteniendo el resultado de
   la ejecución continua. No se promete serializar un grafo autograd vivo entre llamadas.
   Un checkpoint unipieza no se asumirá suficiente para varios slots.
5. Aislamiento de consultas: clones, soporte anterior a decidir y ninguna mutación del receptor,
   incluidos sus gradientes y RNG cuando un probe falla.
6. Pruebas de ausencia de fuga temporal, separación genealógica, estados cruzados, controles
   duplicados y coherencia entre coste declarado y ejecución real.

La API devolverá efectos separados, máscara de disponibilidad, incertidumbre, costes,
identidad del dominio y motivos de rechazo. La verificación dura será externa al predictor;
`automatic_deployment_allowed=False`. Un score no autoriza implantar una pieza.

## 5 Dos experimentos causales distintos

### F Coinserción desde el mismo padre

El núcleo utilizará un padre que ya conoce A y cuatro brazos emparejados: NOOP, P, Q y P+Q.
Todos parten del mismo checkpoint, con AdamW fijo, igual calendario, ejemplos y pasos.
La inicialización de P será idéntica en P y P+Q; lo mismo para Q. Sus RNG serán independientes
del orden en que se ejecuten otros brazos.

La composición primaria será paralela en un mismo sitio:

`x_nuevo = x + tanh(gP)·(P(x,sP) − x) + tanh(gQ)·(Q(x,sQ) − x)`

P y Q reciben el mismo x; no intercambian estado. El orden de suma queda fijado para reproducibilidad.
La ausencia de una pieza significa contribución nula y sin escrituras, no una pieza aleatoria.
Los dos slots y el tratamiento de gates ficticios se mantendrán coherentes en los controles.

Para una medida Y, el efecto de interacción será:

`I(P,Q) = Y(P+Q) − Y(P) − Y(Q) + Y(NOOP)`

También se registrará `M(Q|P) = Y(P+Q) − Y(P)`. Ésta es la mejora marginal relevante al elegir Q.
Una interacción positiva no basta: dos piezas malas pueden presentar interacción positiva
y seguir siendo peores que NOOP. Se publicarán los cuatro resultados absolutos.

La precisión es una escala acotada; su saturación afecta al contraste. Se medirán además pérdida
y área bajo la curva de aprendizaje, sin convertir un signo favorable en una escala en
«sinergia universal». El factorial identifica efectos bajo este protocolo de coadaptación,
no una propiedad intrínseca de los programas en cualquier entrenamiento.

### E Inserción en un receptor que ya contiene P

P se establecerá primero en A. La propuesta comienza desde la inicialización del cuerpo/readout
anterior al aprendizaje A de F, inserta P neutral y entrena cuerpo, readout, P y gate durante
256 pasos. Así no se depende exclusivamente de añadir una pieza a un padre que ya domina A.
Después se guardará el checkpoint completo; la duración se fijará con desarrollo antes del freeze.

Desde ese mismo receptor se compararán mantener P y añadir cada Q. Habrá dos condiciones:
P y su gate congelados, o P y su gate plásticos; cuerpo y readout serán entrenables en ambas.
Al iniciar B se reiniciará AdamW en todos los brazos, incluidos mantener P y los estáticos,
preservando el optimizador de A en el checkpoint para rollback. Los parámetros congelados
quedarán fuera de los updates y del weight decay. Congelar pesos no equivale a congelar estado
episódico: sus resets y evolución seguirán un calendario común declarado.

Se exigirá cualificación de A con un panel propio. También se medirá, sobre soporte diagnóstico,
el efecto de desactivar P: haber actualizado pesos no prueba que P sea funcionalmente utilizada.
Los casos de P poco utilizada se conservarán y etiquetarán; no se reemplazarán por campeones.
El tratamiento de padres que no cualifiquen se fijará antes de observar B.
Si casi todas las P son funcionalmente irrelevantes, E será inconclusa para H6: dominar A no
demuestra uso del módulo. Cualquier revisión del establecimiento se hará sólo en desarrollo.

Esta cohorte conecta con el objetivo de módulos establecidos y tiene etiquetas, régimen y
calibración propios. No se mezclarán sus efectos con los del factorial. Se preparará su desarrollo
antes del freeze principal; no se ajustará el modelo después de mirar la reserva F para ganar en E.

## 6 Catálogo y unidad experimental

Cada bloque contendrá **P y cuatro Q de cinco linajes distintos**. Ninguno de esos linajes
aparecerá en otro bloque de la misma campaña ni en otra partición. Los programas se obtendrán
de la fábrica tipada no neuronal, con estratos de tamaño, estado y operaciones fijados antes
de medir utilidad. Se conservarán procedencia, intentos inválidos, motivos de rechazo y
probabilidades de muestreo conocidas; no se inventarán propensiones de toda la búsqueda.
La asignación a P o Q se sorteará antes de observar efectos. Se fijarán cuotas para piezas con
y sin estado en ambos roles y se informará su cruce con tamaño y operaciones. Un estrato vacío
se resolverá en desarrollo, no reemplazando candidatos tras ver B.

Se usarán programas nuevos para las particiones principales. Los datos históricos ya vistos
seguirán siendo desarrollo. No se seleccionará la reserva por predicciones favorables, calidad
en B o pertenencia a campeones. Si se necesita enriquecer un estrato escaso en el piloto,
se declarará esa distribución y se reservará también una muestra no enriquecida.

Un bloque-contexto F necesita diez brazos centrales, reutilizando controles realmente idénticos:
NOOP, P, cuatro Q y cuatro P+Q. Produce cuatro factoriales, pero no cuatro réplicas independientes.
La identidad del control incluye checkpoint, optimizador, datos, inicialización, horizonte y backend.

La comparación de sitios mantendrá **ancho 16 fijo, PRE_BODY frente a POST_BODY**. Así se evita
confundir ubicación y capacidad como ocurriría al contrastar 16 PRE con 32 POST. El padre podrá
compartirse sólo cuando sus pesos e identidades coincidan realmente. El nuevo dominio de 16 POST
se verificará; V1/R1 congeladas sólo serán consultadas en el subconjunto 16 PRE admitido por R3.
Esta matriz no demuestra generalización entre anchuras.

Serial P→Q y Q→P, otras anchuras, otros layouts de entrada y conexiones de estado compartido
serán desafíos distintos, no variantes mezcladas en la prueba principal. No se realizará el
producto cartesiano de todas las topologías en esta fase.

## 7 Matriz acotada y presupuestos

### Piloto de desarrollo

Doce bloques, cuatro por layout SET, SEQUENCE y GRID: **60 linajes nuevos**. Cada bloque se
cruzará con dos tareas elegidas por mecanismo antes de mirar efectos, dos semillas de datos,
dos inicializaciones y las dos posiciones. Son `12 × 2 × 2 × 2 × 2 = 192` bloques-contexto.

Habrá 1.920 trayectorias centrales. Los nueve brazos no NOOP tendrán controles estáticos de
parámetros y MAC; si ambos controles son idénticos se ejecutarán y contarán una sola vez.
El techo sin deduplicación es `192 × (10 + 18) = 5.376` trayectorias, más la preparación de padres.
Doce bloques no bastan para una confirmación amplia; el piloto mide señal, variabilidad y coste.

Para P y cada Q individual, el control sustituye esa pieza. Para cada P+Q, **P se conserva y se
sustituye sólo Q** por el estático igualado: ése es el control limpio de la decisión incremental.
Reemplazar todo P+Q por un único estático mide otra pregunta. No se incluye como comparación
global adicional en el techo de 28 brazos por contexto, ni se afirmará haberla realizado.

Se observarán horizontes 64, 256 y 512 dentro de una trayectoria larga compartida cuando la
configuración lo permita, sin elegir un horizonte distinto para cada candidato. El horizonte
principal propuesto sigue siendo 256. Cualquier cambio se justificará con aprendizaje y ruido
del desarrollo, no con la victoria de una arquitectura de compatibilidad.

### Campaña F principal provisional

| Partición | Bloques | Linajes nuevos | Bloques-contexto | Brazos centrales |
|---|---:|---:|---:|---:|
| Ajuste y validación agrupada | 18 | 90 | 576 | 5.760 |
| Calibración separada | 12 | 60 | 384 | 3.840 |
| Reserva prospectiva | 24 | 120 | 768 | 7.680 |
| Total | 54 | 270 | 1.728 | 17.280 |

Cada bloque se cruza con cuatro tareas de su layout, dos semillas de datos, dos inicializaciones
y dos posiciones: 32 bloques-contexto. El máximo con ambos estáticos distintos es **48.384
trayectorias**, antes de padres. Los 24 bloques reservados contienen 120 linajes, pero las decisiones
comparten P y las cuatro Q dentro de cada bloque: no hay 768 réplicas independientes.

Éste es un dimensionamiento propuesto, no una garantía de potencia ni una campaña autorizada.
Si el piloto muestra precisión insuficiente dentro de este techo, se reducirá la afirmación
a exploratoria o se propondrá otro presupuesto antes de abrir la reserva. No se ampliará N
después de mirar el resultado reservado buscando significación.

### Cohorte E acotada

Se propone reutilizar programas de 6 bloques de ajuste, 12 de calibración y 12 de reserva de F,
equilibrados por layout y sin cambiar de partición. Con dos tareas, dos semillas de datos,
dos inicializaciones y dos posiciones: **480 bloques-contexto**.

Cada uno tendrá mantener P y cuatro P+Q en dos regímenes de plasticidad: 10 brazos centrales.
Hasta ocho controles estáticos por régimen, igualando el incremento de Q y la política de
plasticidad de P: máximo **12.480 trayectorias**, más 480 preparaciones de P como cota conservadora.
La cohorte puede permanecer diagnóstica si el número de bloques no permite inferencias precisas.
Sus 12 bloques de calibración tampoco justifican cobertura por cada layout o modalidad escasa.
E comparte programas y particiones con F: es un contraste de régimen, no una réplica independiente
de descubrimiento de arquitecturas. Sus resultados serán secundarios y no rescatarán un principal F negativo.

Piloto + F + E suman como máximo **66.240 trayectorias de adaptación**, sin padres, preparaciones
ni diagnósticos adicionales. Una trayectoria contiene muchos updates: estas cifras no son pasos
ni estimaciones de horas. Los checkpoints intermedios no se cuentan como experimentos nuevos.

## 8 Particiones y generalización

Los splits se asignarán antes de obtener etiquetas nuevas. Cada programa exacto, expansión
canónica equivalente conocida, ancestro y descendiente permanecerá en una partición. La
similitud aproximada de embeddings no será un criterio para fusionar programas.

Dentro de ajuste habrá folds agrupados por bloques completos. Las semillas de datos se cruzarán
con varios bloques; validación y calibración usarán streams separados. No se asignará un único
mecanismo exclusivamente a un fold: eso confundiría linaje, tarea y semilla. La normalización,
los embeddings y los hiperparámetros se aprenderán sólo con el lado de ajuste correspondiente.

Se distinguirán tres preguntas:

1. **Principal:** P y Q de linajes nuevos, datos nuevos, mecanismos y geometría conocidos.
2. **Diagnóstico de composición:** piezas conocidas en parejas no vistas. Se retendrán aristas
   P–Q completas, en todos sus contextos, dentro del atlas de desarrollo, dejando disponibles
   las observaciones individuales. No añade trayectorias ni acredita generalización genealógica.
3. **Diagnóstico de contexto:** semillas nuevas y tareas dejadas fuera en validación de desarrollo;
   anchuras o topologías nuevas serán fuera de dominio, no prueba automática de utilidad externa.

No se entrenará con etiquetas finales ni con el máximo observado de una reserva. Si el esquema
de dependencia real no coincide con el previsto, se arreglará el diseño antes del test o se
declarará la limitación; no se partirá un linaje para aumentar artificialmente el tamaño muestral.

## 9 Representación y arquitectura

### Grafos de programas

El encoder recibirá el IR físico expandido y certificado, no sólo una secuencia de genes.
Los nodos describirán operación, tipos, formas, ejes, máscaras y atributos. Las aristas conservarán
dependencia dirigida y puerto del operando; los parámetros compartidos serán explícitos.
El flujo instantáneo se separará de las dependencias `STATE_WRITE(t) → STATE_READ(t+1)`.

Una arquitectura de paso de mensajes es una candidata razonable para estas dependencias; su
utilidad aquí debe medirse. El precedente metodológico es
[Gilmer et al., 2017](https://proceedings.mlr.press/v70/gilmer17a.html), no evidencia de que
un encoder de grafos vaya a superar las referencias de GALAXY.

### Contexto del organismo

Se combinarán representación de P, Q, sitio, régimen de plasticidad y resúmenes del receptor:
activaciones, errores, capacidades observables y recursos. Los probes usarán un soporte acotado,
inicialmente hasta 64 ejemplos de A y 64 de B, en clones y sin ver el panel exterior.
El coste y la información de esos probes serán iguales entre comparadores que los utilicen.
En datos episódicos el muestreo conservará episodios, resets y alineación; no se extraerán
ejemplos aislados que destruyan la correspondencia de memoria. El límite contará llamadas:
en el esquema de dos llamadas serán hasta 32 episodios completos por panel.

Los canales estructural y funcional serán separables. Las firmas internas de una rama pueden
ser informativas aunque el gate externo sea neutral. Ningún hash, ID de linaje, nombre verdadero
de tarea o condición de campeón será entrada del predictor principal. Los recursos calculables
se obtendrán del verificador, no se sustituirán por estimaciones neurales.
Se prohibirán resultados de adaptación, paneles exteriores, lesiones futuras y efectos de
controles como características previas a decidir. Cada campo tendrá rol y momento de disponibilidad.

### Escalera de modelos

| Modelo | Función en el experimento |
|---|---|
| Aditivo | Predecir P+Q a partir de efectos individuales, con interacción cero |
| Ridge o árbol pequeño | Usar descriptores conjuntos e interacciones explícitas baratas |
| MLP concatenada | Control neural sin estructura relacional especializada |
| Paso de mensajes | Representar dependencias sin atención |
| Atención relacional | Intercambiar información entre programa, otro módulo y receptor |
| Refinamiento compartido | Revisar esas representaciones durante 1 o 3 iteraciones |

El predictor aditivo aprenderá también de los brazos individuales del nuevo atlas, sin acceder
a las etiquetas de test. Los baselines conjuntos recibirán la misma información permitida que
el relacional. La comparación principal no opondrá un árbol antiguo con pocos datos a una red
moderna que vio todos los pares.

Propuesta inicial: embeddings de 32–64 dimensiones y hasta 100.000 parámetros por predictor
neural individual. Se admitirá un máximo de 18 configuraciones incluidas ablaciones y variantes
por cohorte, con tres semillas y hasta tres folds agrupados: **162 ejecuciones de ajuste**.
Se reservarán hasta 18 refits finales —seis configuraciones por tres semillas—, techo total 180.
La purga de streams compartidos y el soporte efectivo de los folds se comprobarán en el piloto;
reducir folds no convierte sus filas en independientes. Las semillas no son nuevos linajes.
Todo ensemble y su coste se declararán como configuración, sin sumar miembros gratis. Se
seleccionará arquitectura en desarrollo y se congelará antes de calibrar y abrir la reserva.

### Aprendizaje del evaluador

El aprendizaje será supervisado con efectos de los twins, sin RL en esta fase. Se empezará con
regresión regularizada y pérdida robusta para los efectos; una pérdida de ranking dentro del
pool será una ablación registrada, no una mejora añadida sólo al modelo favorecido.
Todas las variantes neurales comparadas por arquitectura usarán el mismo objetivo y etiquetas.

Se probará una parametrización residual explícita: estimar el efecto individual de Q y añadir
una corrección de interacción, de modo que `M(Q|P) = delta(Q) + I(P,Q)` en F. El modelo aditivo
fija esa corrección en cero. Esto permite preguntar si las relaciones explican algo adicional
sin obligar al modelo a reaprender toda la calidad individual. La parametrización no se
trasladará sin validación a E, que tiene otro estado inicial y otro estimando.

Las salidas A y memoria conservarán máscaras y pérdidas separadas; su ausencia no se imputará
como cero. Los pesos entre objetivos y cohortes se fijarán en desarrollo. Los intervalos del
efecto marginal se calibrarán sobre ese efecto compuesto: sumar intervalos independientes de
Q e interacción no garantiza su cobertura conjunta. Durante la obtención de etiquetas y el
test, el evaluador estará congelado; no se realimentará con sus propias elecciones reservadas.

## 10 Refinamiento y ablaciones

Una celda con pesos compartidos actualizará representaciones mediante residual amortiguado,
normalización y límites numéricos. Cero iteraciones significa encoder inicial sin reciclaje;
una y tres significan ese número de actualizaciones adicionales. Se conservarán los mismos
probes y no habrá entrenamiento extra del receptor dentro del ciclo.

El principio de intercambiar representaciones relacionadas y reciclar predicciones tiene un
precedente en [AlphaFold2, Jumper et al., 2021](https://www.nature.com/articles/s41586-021-03819-2).
Su traslado a GALAXY es una hipótesis de diseño: no se copiará geometría proteica, MSAs ni
restricciones triangulares sin una justificación propia para programas.

Se comparará refinamiento con una red sin reciclaje de profundidad o coste semejante. También
se medirá la curva calidad–latencia: compartir pesos puede igualar parámetros sin igualar cómputo.
Las predicciones intermedias podrán analizarse, pero no se elegirá el número de iteraciones
por su resultado exterior. La elección será fija antes del test.

Las ablaciones mínimas quitarán relaciones, contexto, probes funcionales y atención; la
comparación aditiva aislará si basta sumar efectos. Habrá una prueba de invariancia ante renombrar
IDs y ordenar nodos sin alterar semántica. El orden de operandos reales nunca se borrará.

Los pesos de atención son un diagnóstico, no una explicación causal; esa precaución coincide
con los resultados de [Jain y Wallace, 2019](https://aclanthology.org/N19-1357/). Se contrastarán
con ablaciones de módulos y estado, distinguiendo desactivar después de entrenar de entrenar
sin el módulo. Ninguna de estas intervenciones se sustituye por un mapa de atención atractivo.

## 11 Selección y referencias operativas

En F, P es fija dentro del pool: el selector elige una de las cuatro Q o **no añadir Q**.
Este último control es P sola; **no es el NOOP global sin P**. Se publicarán ambos contrastes
para no atribuir al selector una ganancia causada únicamente por P.

El resultado principal usará **dos pruebas candidatas adicionales más el control P adaptado**,
después de registrar ranking y predicciones. Se elegirá entre esos dos P+Q y P usando sólo B
interno. El coste operativo incluye las tres adaptaciones, aunque P se reutilice entre políticas
en la auditoría; no se presentará como coste total de sólo dos entrenamientos. El panel B exterior
se abrirá tras registrar la elección. Un fallo consume presupuesto y no concede una tercera Q.

El auditor ejecutará todas las opciones del pool para medir oportunidades y regret; sus
resultados no se revelarán al selector. La referencia uniforme será la esperanza exacta sobre
las doce parejas ordenadas de Q, con la misma elección interna y desempate. Eso reduce ruido
del auditor sin otorgar doce pruebas a una ejecución operativa.

Se incluirán reglas de recursos, predictor aditivo y el mejor modelo sencillo fijado en desarrollo.
Se informará también la **primera recomendación sin adaptación revelada**, separando ranking
directo de utilidad apoyada en pruebas. En E se aplicará la misma lógica, con P ya establecida.

V1/R1 mediante R3 serán referencias históricas sólo en la subcohorte unipieza compatible.
No se las forzará a aceptar P+Q o P aprendida ni se presentará esa extrapolación como baseline válido.

## 12 Métricas y análisis

El contraste principal, en F, será la precisión B de la política relacional frente al mejor comparador
sencillo prefijado, ambos con dos pruebas candidatas y el control P. Se informarán diferencias frente a uniforme,
P, NOOP y estáticos. Media por layout y mecanismo con pesos prefijados, sin ponderar más una
tarea porque produjo más filas o porque dio mejores resultados.

Los resultados secundarios serán:

- MAE de efecto marginal e interacción, ranking dentro del pool y errores de signo fuera de
  una región práctica alrededor de cero fijada antes del test.
- Precisión absoluta, pérdida, AUC, ganancia por update y estabilidad entre inicializaciones.
- Retención A después de B, uso causal de estado y retorno a A cuando esté medido.
- Calidad frente a coste total, cobertura de intervalos y riesgo entre decisiones aceptadas.
- Distribución por bloque y por tarea, incluida contribución de cada bloque a la mejora agregada.

El máximo observado del pool será un techo retrospectivo ruidoso, no un objetivo alcanzable
garantizado. Su estabilidad se comprobará entre inicializaciones y mediante selección interna
evaluada en el panel exterior, sin elegir campeones por el exterior.

La incertidumbre de los contrastes agrupará bloques completos de cinco linajes y conservará
dependencias de tareas y semillas compartidas. Se propondrá remuestreo cruzado de bloques y
semillas de datos dentro de mecanismo, comprobado en desarrollo; las inicializaciones y sitios
no se contarán como muestras independientes. Con sólo dos semillas, la generalización sobre
datos tendrá precisión limitada. Se publicará además sensibilidad dejando fuera bloques.

Antes de la reserva se fijarán el efecto mínimo de interés, precisión requerida y procedimiento
estadístico con los componentes de variación del piloto. El margen práctico debe justificarse
por utilidad y coste, no reducirse hasta que el piloto parezca ganador. No se traslada ni se
rebaja retrospectivamente el gate histórico de +1 pp de GALAXY.3.

Habrá una comparación principal. H1–H6 y las salidas secundarias llevarán intervalos y corrección
de multiplicidad si se formulan conclusiones confirmatorias sobre ellas. Un hallazgo secundario
no rescatará un principal negativo. Se conservarán todos los resultados y fallos.

## 13 Incertidumbre y fuera de dominio

Calibración separada del ajuste y de la selección de arquitectura, con grupos que respeten
la dependencia del experimento. Se preservará el arreglo de R3 que separa novedades en variables
constantes de distancias continuas; no se dejará que una constante infle todo el umbral.

Se propondrán intervalos nominales del 90 %, indicando población, agrupación y supuestos.
Un cuantil finito con pocos grupos no garantiza precisión ni cobertura por layout. Si la salida
carece de soporte suficiente se devolverá `unavailable`, no cero ni un intervalo artificialmente
estrecho. La garantía marginal no se extenderá automáticamente a las piezas seleccionadas.

Los desafíos OOD distinguirán entradas inválidas —rechazo duro— y consultas válidas pero nuevas,
como tamaños, topologías o distribuciones fuera del ajuste. Se fijarán desafíos y umbrales en
desarrollo, midiendo falsas alarmas dentro del dominio y detección/error fuera de él. Ningún
detector se describirá como capaz de reconocer toda novedad.

El núcleo presupuestado utilizará tareas dejadas fuera en desarrollo y pruebas de contratos,
sin nuevas trayectorias. Evaluar error real en anchuras o topologías nuevas requiere datos
adicionales: quedará pendiente de un anexo con cupo y presupuesto, no incluido en las 66.240.
Los análisis OOD y de aristas retenidas consumirán configuraciones del techo de ajuste, no
constituirán una búsqueda adicional ilimitada.

La conservación será un perfil secundario, con riesgo y cobertura entre aceptaciones, oportunidades
rechazadas y número de decisiones. Recomendar siempre no añadir no acredita selección útil.
No se habilitará protección automática sin soporte suficiente y un criterio de riesgo seleccionado
congelado antes del test. El perfil de adquisición no tendrá un veto universal por pérdida de A.

## 14 Memoria y pendientes que no se deben ocultar

Los programas con estado conservarán diagnósticos natural, permutado y reset, además de precisión.
En pares se intervendrá el estado de P, el de Q y ambos por separado, manteniendo datos y pesos.
Una diferencia causal de estado no equivale a conservación de A ni a memoria de largo plazo.
La semántica episódica actual es acotada; no demuestra recuerdo durante una vida arbitraria.

Por checkpoint aplicable se fijarán ocho permutaciones por objetivo de intervención, una
condición reset por objetivo y una natural común: hasta 28 evaluaciones para P, Q y ambos.
Las intervenciones inaplicables se enmascararán. Las ocho permutaciones son repeticiones del
diagnóstico, no ocho organismos independientes.

Un panel diagnóstico prefijado, hasta 24 bloques-contexto por partición y cohorte cuando sean
aplicables, medirá estas intervenciones y retorno a A durante 128 pasos desde clones finales.
No se elegirá por calidad observada. Son como máximo 144 casos para F y E; su coste de inferencia
y las trayectorias de retorno se registrarán aparte. El retorno se limitará a los diez brazos
centrales por caso: como máximo **1.440 trayectorias de 128 pasos**, sin nuevos estáticos de retorno.
Por tanto, no respaldará una comparación de recuperación frente a todos los estáticos. Si no hay
casos con estado, se informará esa cobertura, sin fabricar efectos nulos.
El techo de inferencias de este panel es `144 × 10 × 28 = 40.320` evaluaciones de panel, no updates.
El retorno usará clones y un stream común entre brazos de cada comparación.

Reparación con un receptor realmente lesionado necesita otro contrato y distribución de datos.
Sigue pendiente de R3: no se habilitará una cabeza de reparación aprendida de lesiones simuladas
para cualquier daño. Esta campaña no añadirá un factorial de lesiones a todos sus brazos.
Texto real, visión, RL y entradas/salidas diferentes tampoco se declararán validados por los
mecanismos procedurales SET/SEQUENCE/GRID.

## 15 Costes y uso del equipo

Igualar datos, pasos y optimizador no iguala parámetros ni cómputo: P+Q cambia capacidad.
Los estáticos y las curvas calidad–coste responderán a esa diferencia. No se añadirán parámetros
inactivos sólo para aparentar igualdad. Si un control exacto no existe, se registrará como tal;
no se redondeará silenciosamente ni se contarán PARAM y MAC idénticos como dos observaciones.

El coste incluirá preparación de padres, fabricación rechazada, verificaciones, probes, predictor,
adaptaciones, auditoría y calibración. Se separará coste de investigación y coste operativo amortizado.
Una comparación bajo techo total común, si se incluye, tendrá su propio protocolo: puede cambiar
el número de adaptaciones y no sustituye el estimando a igual exposición.

Se conservará Mamba `ml-repro-pytorch`. La calibración futura comparará CPU con concurrencia acotada
y RTX 5090 sobre estas cargas, usando tiempos y determinismo, nunca precisión favorable.
La GPU es candidata para batches de probes y predictores; las piezas pequeñas heterogéneas pueden
rendir mejor en CPU. No se llenará VRAM como objetivo ni se cerrarán servicios sin autorización.

Reservas iniciales: al menos 6 GiB de VRAM, 12 GiB de RAM y 30 GiB de disco libres; concurrencia
ajustada a picos medidos. Checkpoints completos cada 16 pasos de adaptación y por época del
predictor, escrituras atómicas, manifiestos, reanudación y sesiones de hasta dos horas si se desea.
Una pausa conserva el trabajo; no cambia la matriz ni descarta candidatos por su resultado.

Se publicarán throughput y ETA después del piloto. El techo de trayectorias no es una promesa
de duración: también cuentan horizontes, estados, controles y entrenamiento del evaluador.
El presupuesto de horas y almacenamiento se aprobará antes de la campaña principal; si no cabe,
se revisará el alcance antes de la reserva. No habrá búsqueda ilimitada ni autoarranque por este plan.

## 16 Secuencia y puntos de decisión

| Etapa | Trabajo futuro | Condición para continuar |
|---|---|---|
| A Contratos | Carrier de pares, IR relacional, estados, rollback y splits | Pruebas técnicas, ausencia de fuga y recursos verificables |
| B Piloto F | Doce bloques, horizontes y controles; primeros baselines | Coste medido, ruido estimado y oportunidades repetibles |
| C Desarrollo | Datos F y E de ajuste; escalera acotada de modelos | Selección de modelo y comparador sin tocar reserva |
| D Registro definitivo | Matriz, márgenes, análisis, presupuesto, modelos y calibración | Freeze previo a resultados reservados |
| E Evaluación | Reservas F y E, decisiones registradas y auditoría | Una sola evaluación del protocolo fijado |
| F Interpretación | Resultados completos, costes, limitaciones y ficha de dominio | Decidir adopción, simplificación o cierre inconcluso |

Si el piloto no encuentra oportunidades estables, se analizarán por separado catálogo, horizonte
y señal de etiquetas. Como máximo se propondrá una revisión de desarrollo acotada y versionada;
no se repetirá indefinidamente hasta obtener un signo favorable. Los datos del piloto no se
convertirán después en reserva ni se usarán sólo los casos ganadores para ajustar el modelo final.

Los controles pueden mostrar que una red estática igualada sigue siendo mejor. En ese caso,
el predictor podría ser útil dentro del catálogo de primitivas sin demostrar superioridad de
ese catálogo frente a arquitecturas convencionales. Ambas conclusiones se mantendrán separadas.

## 17 Cierre y relación con GALAXY.4

La entrega técnica incluirá contrato nuevo, atlas de pares, grafo de procedencia, splits,
predictores versionados, fichas de dominio, predicciones previas al test, resultados negativos,
incertidumbre, costes, pruebas de reanudación y scripts de análisis reproducibles.

El informe decidirá por componentes:

- Si atención o refinamiento mejoran utilidad y justifican coste, se considerará incorporarlos.
- Si sólo gana el modelo sencillo, se conservará ese modelo; no se forzará una arquitectura mayor.
- Si mejora predicción pero no selección, habrá evidencia predictiva, no autonomía demostrada.
- Si sólo funciona coinserción, no se afirmará compatibilidad validada con módulos consolidados.
- Si no se distinguen las alternativas, se cerrará como inconcluso bajo el presupuesto fijado.

GALAXY.4 podrá planificarse con una interfaz útil y límites explícitos, inicialmente en sombra,
pero este plan no da un pase automático ni exige resolver toda la homeostasis de GALAXY.5.
Refinar embeddings en 3.5 no es revisar parches: esa función sigue siendo de GALAXY.4.5.

## 18 Registro que debe completarse antes de ejecutar la reserva

- [ ] Versión del carrier, semántica de estado y backend; pruebas de neutralidad y rollback.
- [ ] Catálogo, genealogía, distribución de muestreo, splits y hashes de paneles por rol.
- [ ] Matriz F/E definitiva, horizonte, tratamiento de no cualificación y fallos.
- [ ] Cómputo, almacenamiento, límites de concurrencia y política de pausa/reanudación.
- [ ] Entradas permitidas, conjunto de configuraciones, semillas y procedimiento de selección.
- [ ] Un modelo principal, un comparador fuerte y reglas exactas de ranking y desempate.
- [ ] Efecto mínimo útil justificado, precisión, dependencia estadística y multiplicidad.
- [ ] Calibración por dominio, salidas no disponibles, umbrales OOD y riesgo seleccionado.
- [ ] Diagnósticos de estado/retorno, controles estáticos y coste de la auditoría.
- [ ] Freeze de código, configuración, modelos y análisis antes de revelar resultados finales.

La decisión inmediata recomendada es preparar A y B cuando se autorice la implementación,
no lanzar desde el inicio toda la matriz. Este turno deja únicamente el recorrido planificado.
