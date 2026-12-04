# GALAXY.3 Plan de compatibilidad funcional aprendida

Fecha: 15 de octubre de 2026. Estado: planificación de la apertura exploratoria solicitada.
Este plan no inicia implementación, entrenamiento, descargas ni servicios.

## 1 Decisión y objetivo

Abrir GALAXY.3 para aprender **qué pieza encaja, dónde, para qué necesidad y con qué riesgos**.
El resultado será un evaluador de compatibilidad de programas existentes, no un generador ni
un controlador completo del organismo. Usará el atlas de GALAXY.2 y nuevas pruebas acotadas,
manteniendo fijos la DSL física, el optimizador de las pruebas y los contratos de seguridad.

La pregunta principal es si las predicciones ayudan a elegir piezas mejor que reglas sencillas
con el mismo presupuesto de evaluación. Una pieza puede mejorar B y perjudicar A; comprender
y anticipar ese compromiso también es parte de la compatibilidad.

### Apertura y obligaciones anteriores

El usuario ha decidido continuar con la planificación de GALAXY.3. La implementación futura
deberá registrar un manifiesto de apertura exploratoria independiente, sin cambiar los archivos
congelados ni hacer que el gate histórico de GALAXY.2 devuelva un pase artificial.

| Elemento | Estado que se conserva | Consecuencia |
|---|---|---|
| Revisión focalizada R1.4-R2 | Completada e interpretada | Atlas disponible para desarrollo |
| Utilidad de algunas piezas | Evidencia interna favorable | Justifica estudiar compatibilidad |
| Superioridad de MAP como buscador | No demostrada | No se impone MAP como fuente privilegiada |
| Gate U y factorial estructura×update | Pendientes | El optimizador sigue fijo en GALAXY.3 |
| Validaciones externas históricas | Pendientes | No se afirma generalización a modalidades reales |
| GALAXY.3 | Apertura exploratoria planificada | Su propia evaluación decidirá si sirve |

Esta decisión separa un objetivo de investigación del cierre del protocolo histórico. La nueva
compatibilidad puede estudiarse sobre estructura con AdamW fijo, sin afirmar que ya se descubrió
un optimizador superior. Al concluir se informarán por separado avance exploratorio y pendientes.

## 2 Punto de partida y carencia principal

R1.4-R2 contiene 864 contextos, 288 ocurrencias de programas, 284 hashes distintos y 144 linajes
fuente. Los 144 padres califican y las lesiones son informativas. La caminata presentó mejoras
frente a NOOP y a los estáticos; la memoria y la conservación son heterogéneas. El
[informe de resultados](../galaxy_2/docs/R1_4_R2_RESULTS.md) conserva las cifras y sus límites.

La auditoría de planificación encuentra dependencias que deben gobernar el diseño:

- Hay 48 semillas fuente y 48 paneles distintos por rol. Cada semilla comparte datos entre
  métodos, selecciones y receptores.
- Los 144 IDs de padre corresponden a 96 hashes de pesos; ancho 16 antes/después del cuerpo
  comparte el padre inicial. Tampoco son independientes sus máscaras de lesión.
- Unir sólo semilla fuente y programa exacto deja 44 componentes, todavía sin completar la
  genealogía. Ese número no certifica independencia estadística.
- **280 de 284 programas aparecen en una sola tarea.** Los otros cuatro aparecen en dos por
  coincidencia, no por un cruce experimental diseñado.
- De 216 diagnósticos episódicos, 189 efectos natural−permutado son cero, 19 positivos y ocho
  negativos. Sólo 96 filas tienen estado persistente. Es una etiqueta escasa y condicional.
- No hay fallos numéricos en esta matriz. No permite entrenar y validar por sí sola un detector
  aprendido de inestabilidad.

Por eso, el siguiente gasto experimental debe incluir **las mismas piezas en varias tareas**.
Repetir sólo campeones en su tarea original no identifica adecuadamente la interacción entre
estructura y contexto. Todo R1.4-R2 ya inspeccionado se tratará como desarrollo, no como test
prospectivo virgen de GALAXY.3.

## 3 Contrato de una consulta de compatibilidad

Una consulta recibe el programa verificado, el receptor, el lugar de inserción, el estado actual
observable, la necesidad de la tarea y los límites de recursos. También declara el régimen:
adquirir B desde un padre que conoce A, o reparar un padre ya lesionado. Son estados iniciales
distintos y no deben compartir indiscriminadamente las mismas características.

### Entradas permitidas antes de decidir

- IR físico tipado, dependencias, layout, operaciones y accesos declarados a estado.
- Parámetros, MAC lógicos, operaciones no MAC, activaciones máximas y estado calculados por
  el verificador. Lo calculable no se sustituye por una predicción neuronal.
- Ancho, ubicación, interfaz y resumen observable del receptor.
- Precisión y estadísticas previas en un panel diagnóstico propio, nunca en el test final.
- Descriptores de entradas, activaciones y errores sobre una muestra de soporte disponible
  antes de insertar. Primera propuesta: hasta 64 ejemplos de A y 64 de B por consulta.
- Presupuesto de adaptación y restricciones. R1.4-R2 sólo informa un presupuesto: inicialmente
  no se aprenderá a extrapolar a otras duraciones de entrenamiento.
- Para reparación, diagnóstico del daño ya ocurrido. No se usa información del daño futuro
  para predecir una decisión anterior a la lesión.

El nombre verdadero del mecanismo sólo se permite en un baseline explícito de tarea conocida.
El predictor principal obtiene contexto de las observaciones, sin un identificador que revele
la regla generadora. Los hashes, semillas, método de búsqueda, condición de campeón y propensiones
sirven para trazabilidad, agrupación y análisis, no como características principales.

### Salidas separadas

| Salida | Etiqueta de referencia | Interpretación |
|---|---|---|
| Beneficio de adquisición | Precisión B candidato menos NOOP | Utilidad tras adaptación fijada |
| Conservación | Precisión A tras B candidato menos NOOP | Interferencia o protección observada |
| Reaprendizaje | Diferencia de AUC al retornar a A | Recuperación con entrenamiento |
| Reparación | Diferencia de AUC tras lesión del padre aprendido | Ayuda estructural bajo daño conocido |
| Uso episódico útil | Natural menos permutado y natural menos reset | Efecto de la correspondencia del estado |
| Incertidumbre y cobertura | Errores reservados, desacuerdo y distancia al soporte | Cuándo la predicción no es fiable |

También se conservarán los contrastes frente a estáticos como objetivos secundarios. Los dos
controles que coinciden son una misma observación, no dos ejemplos independientes.

`state=null` significa no medido, no efecto cero. Las cabezas con soporte insuficiente deben
devolver esa condición. No se entrenará un clasificador de fallos con una sola clase; los fallos
duros siguen detectándose mediante verificación y ejecución protegida. Si se crea después una
cohorte de estrés, tendrá protocolo y distribución separados.

Quedan prohibidos como entradas `effects`, curvas posteriores, resultados de controles y
`absolute.A_before`, que procede del panel final A. Para el dominio inicial se usará el diagnóstico
de qualification disponible antes de decidir. Una comprobación automática verificará esta
frontera temporal en cada característica.

## 4 Arquitectura propuesta

El recorrido será:

`consulta → verificación dura → descriptores y embeddings → efectos e incertidumbre → ranking o NOOP → prueba en sombra`

La verificación dura conserva tipos, interfaces, causalidad, estado, límites de recursos,
neutralidad inicial y rollback exacto. Ninguna puntuación aprendida puede anular un rechazo.

### Representación estructural y funcional

Primero se extraerán descriptores del IR: profundidad, tipos, reducciones, desplazamientos,
interacciones, dependencias y estado. Una firma funcional complementará la estructura mediante
probes fijos, normas de respuesta y sensibilidad, con pesos iniciales y estado controlados.

Los probes se ejecutarán en sombra sobre clones y muestras ajenas al test. No alterarán pesos,
estado persistente ni RNG del receptor. El coste de extraerlos se cargará a la selección. Como
el gate neutral anula inicialmente el efecto externo de la rama, se medirá la función interna
aislada; una salida global idéntica al padre no significa que todas las piezas sean equivalentes.

Se mantendrán tres nociones distintas: equivalencia exacta certificada, parentesco estructural
y similitud funcional aproximada. Sólo la primera permite deduplicación semántica segura. Dos
embeddings cercanos no autorizan borrar una pieza ni fusionar estados o historiales.

### Escalera de modelos

1. Efecto cero, media de desarrollo, reglas de recursos y vecinos sobre descriptores.
2. Regresión ridge y árboles pequeños regularizados con las mismas entradas permitidas.
3. MLP pequeña de dos codificadores: programa y contexto, embeddings de 32–64 dimensiones,
   interacción explícita y cabezas separadas. Tope inicial propuesto: 100.000 parámetros.
4. Ensemble de tres inicializaciones si mejora la estimación de incertidumbre; sus miembros
   no cuentan como réplicas científicas independientes.

Se limitará la búsqueda a seis configuraciones por familia de modelo, con folds y presupuesto
registrados. Los modelos complejos deberán justificar su coste frente a los sencillos. Si un
modelo tabular gana, puede constituir la compatibilidad base; no se afirmará una superioridad
neuronal inexistente. Los descriptores funcionales también deberán justificar su coste.

Los ensembles tienen precedente como estimadores prácticos de incertidumbre, pero su desacuerdo
no garantiza calibración ni detección de cualquier distribución nueva. Aquí ambas se medirán.
[Lakshminarayanan et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html).

### Ablaciones obligatorias

Comparar sólo recursos, sólo programa, sólo contexto, programa+contexto sin interacción y el
modelo completo; quitar después las firmas funcionales. Una variante con nombres de tarea y
procedencia será un diagnóstico privilegiado, no el modelo principal. Las ablaciones mostrarán
si se aprende compatibilidad o simplemente tamaño, tarea o categoría de selección.

## 5 Datos cruzados y particiones

### Reconstrucción del atlas

Antes de entrenar se exportarán disponibilidad temporal de cada campo, semilla fuente, hashes
de panel, padre y checkpoint, identificadores de controles compartidos y familia genealógica.
La genealogía se recuperará de `parent_sha256` y `trace` en los eventos originales. Se conservarán
las versiones de protocolo: los resultados R1.3 y R1.4 no se mezclarán como etiquetas equivalentes.

La muestra mitad campeones/mitad no promovidos no es representativa de toda la fábrica. La
propensión 1/416 de los no campeones sólo describe ese muestreo condicional; no corrige el sesgo
de toda la búsqueda ni cubre los promovidos no campeones, ausentes de R1.4-R2.

### Bloque cruzado de desarrollo

Seleccionar **12 piezas, cuatro por layout**, con diversidad estructural y de estado fijada
antes de evaluar. Incluir un campeón, un promovido no campeón, un corto no promovido y una
muestra válida sin selección por calidad por layout; los pools elegibles y sus solapamientos
se registrarán, con deduplicación previa. Equilibrar procedencias de búsqueda sin priorizar el
método que obtuvo la mejor media. Si un estrato no tiene soporte, se detiene la selección para
revisar el catálogo antes de mirar resultados nuevos.

Cada pieza se probará en los cuatro mecanismos de su layout, dos semillas nuevas y los tres
receptores conocidos: **12 × 4 × 2 × 3 = 288 contextos nuevos**. Se comparten padres y NOOP
cuando sus identidades sean realmente iguales. Se conservan todos los resultados y controles,
incluidos los negativos. No se usa `LAYOUT_CAST` para fingir transferencia entre interfaces.

### Validación de desarrollo

Particiones agrupadas por identidades compartidas y genealogía, con cuatro folds cuando la
auditoría permita mantener soporte suficiente. Normalización, selección de características,
hiperparámetros y embeddings se ajustan exclusivamente en el lado de entrenamiento. Separar
calibración de incertidumbre del ajuste del predictor.

Evaluar por separado programas nuevos, contextos nuevos de piezas conocidas y mecanismos
reservados. Para preguntas cruzadas, purgar del entrenamiento los programas emparentados y
semillas compartidas con el test. No hacer un split aleatorio de las 864 filas. Si los componentes
son demasiado grandes, se reduce la afirmación o se obtiene otra cohorte; no se rompen grupos
para producir una métrica favorable.

Los resultados históricos y del bloque cruzado son desarrollo. Dejar fuera un mecanismo se
interpretará como diagnóstico de distribución desconocida, no como validación externa ni prueba
de capacidad en texto real, visión o RL.

## 6 Evaluación prospectiva de selección

### Matriz propuesta

Reservar **24 piezas nuevas para el predictor, ocho por layout**, ajenas a las familias usadas
para ajustar, elegir y calibrar el modelo. Cada layout tendrá dos piezas por cada estrato de
selección descrito arriba, con reglas estructurales y propensiones fijadas. Si no puede obtenerse
una reserva genealógica limpia, se propondrá una cohorte alternativa de muestreo tipado directo
mediante la fábrica no neuronal existente. Esa cohorte tendrá estratos propios de recursos y
estado: un programa recién muestreado no es un campeón ni un promovido histórico. Se congelará
la elección de distribución antes de evaluar utilidad y se ajustará a ella la afirmación final;
no habrá sustituciones individuales guiadas por resultados ni una búsqueda adicional implícita.

Cruzar las 24 piezas con cuatro mecanismos compatibles, cuatro semillas nuevas y dos receptores
conocidos, 16 PRE_BODY y 32 POST_BODY: **24 × 4 × 4 × 2 = 768 contextos**. Así habrá 96 problemas
de elección con ocho opciones cada uno, anidados en 48 combinaciones mecanismo–semilla. Las
mismas ocho piezas de cada layout se reutilizan: no son 768 arquitecturas independientes.

Las cuatro semillas serán réplicas independientes **dentro de cada mecanismo**, derivadas del
namespace reservado, mecanismo, réplica y rol. Datos, padre, inicialización de pieza, batches,
soporte y evaluación tendrán streams separados. Dentro de una comparación se compartirán los
streams pertinentes entre brazos. Se auditarán hashes reales: si persiste dependencia entre
grupos que se pretendían independientes, se corregirá la partición o el remuestreo antes del test.

La afirmación principal será transferencia a estas estructuras no usadas para el predictor,
en mecanismos y tipos de receptor conocidos. Se informará condicionada al catálogo reservado,
con resultados por programa y tarea. La incertidumbre sobre poblaciones de arquitecturas más
amplias no se deduce contando repeticiones del mismo programa como muestras nuevas.

### Procedimiento ciego y presupuesto

Congelar predictor, reglas de decisión, catálogo, semillas, análisis y baselines antes de obtener
resultados reservados. La consulta sólo podrá ver probes de soporte. Cada selector ordenará
las ocho piezas y podrá revelar como máximo **dos evaluaciones de adaptación**; NOOP será una
referencia común cuyo coste también se registra. Elegirá entre esos dos candidatos y NOOP usando
únicamente el panel interno. El test exterior se abre después de registrar la elección.

El auditor podrá evaluar las ocho opciones para calcular regret y comprobar oportunidades
perdidas, pero sus resultados no se revelan al selector. Distinguir coste de esa auditoría
exhaustiva y coste operativo de la política. Un candidato fallido consume presupuesto y queda
rechazado; no se concede una tercera prueba para sustituirlo.

Esta prueba iguala el número de adaptaciones disponibles, **no el coste operativo total**. La
extracción de firmas, inferencia y entrenamiento amortizado pueden hacer más caro al predictor.
Se informará calidad frente a coste completo; sólo una comparación adicional con techo total
común, fijado antes del test, permitiría afirmar ahorro global. Como diagnóstico secundario se
publicará también la primera recomendación sin revelar adaptaciones, para separar ranking y
comprobación interna usando la misma auditoría.

La evaluación primaria mantendrá 256 pasos en B y los paneles y optimizer fijados; 128 pasos
para retorno y reparación en ramas separadas. Antes del freeze definitivo se verificará la
adecuación de esos presupuestos en desarrollo, sin elegirlos por el éxito del selector. Los
criterios de dominio y daño no se rebajarán al observar el test. Se preserva AdamW fijo.

### Baselines y objetivos de decisión

Baselines operativos: NOOP, muestreo uniforme de piezas válidas, regla de recursos y ranking
histórico por descriptores sin interacción contextual. Todos reciben el mismo pool, soporte y
presupuesto de dos evaluaciones. El mejor baseline no contextual se fija con desarrollo como
comparador principal. Ridge, árboles y MLP se comparan además directamente para atribuir el
beneficio al aprendizaje contextual y no a la complejidad por sí misma.

Se preregistrarán dos perfiles de necesidad:

- **Adquisición:** priorizar B bajo límites duros de recursos. Retención, reparación y memoria
  se predicen y reportan, pero no se exige resolver su conservación en este perfil.
- **Conservación:** priorizar B sólo si el límite inferior del beneficio supera cero y el límite
  superior del daño adicional en A frente a NOOP no supera 1 pp; usar intervalos calibrados al
  90% como propuesta inicial. Ante incertidumbre o ausencia de opciones adecuadas, abstenerse.

No se aprenderá todavía una política RL ni un equilibrio universal entre objetivos. El segundo
perfil puede descubrir que no hay piezas aceptables: eso no demuestra fracaso del predictor,
pero tampoco permite declarar éxito de selección por recomendar siempre NOOP.

### Métricas y criterios propuestos

**Entrega técnica obligatoria:** trazabilidad completa, test de fuga temporal, separación
genealógica auditada, filtros duros sin bypass, ejecución en sombra, rollback y reanudación.

**Resultado principal de utilidad:** en adquisición, al menos +1 pp medio de precisión B frente
al baseline fijado y límite inferior del intervalo pareado aproximado de 95% por encima de cero.
La conclusión se limita a dos adaptaciones disponibles, no acredita eficiencia global. El análisis
agrupará receptores por mecanismo–semilla, con remuestreo jerárquico por mecanismo y semilla;
la conclusión se condiciona al catálogo de 24 piezas. Añadir sensibilidad por programa y por
layout; no presentar sólo el promedio ni atribuir significación a 768 filas independientes.

**Predicción:** MAE por salida, errores de signo, ranking dentro del mismo contexto y regret
frente al mejor candidato factible del pool. Las salidas raras llevan su denominador y máscara.
Se contrastará el modelo completo con programa solo/contexto solo; si no mejora, no se afirmará
que identificó interacciones aunque algún ranking siga siendo útil.

**Incertidumbre y abstención:** intervalos nominales de 90%, cobertura y ancho por grupos,
curvas riesgo–cobertura y tasa de oportunidades aceptables rechazadas. Como criterio propuesto
de uso del perfil conservador: cobertura empírica de al menos 85% para beneficio y retención,
y error entre probabilidad predicha y frecuencia observada de daño no mayor de 0,10 en los
grupos con soporte suficiente. El evento de daño será pérdida adicional en A mayor de 1 pp
frente a NOOP. Además se medirán frecuencia y magnitud de violaciones **entre las decisiones
aceptadas**, no sólo cobertura marginal. El nivel de riesgo tolerable y el soporte mínimo de
aceptaciones se fijarán usando desarrollo antes del test. Si ese subconjunto es insuficiente
o viola el criterio, el perfil conservador queda experimental y sin habilitación automática.
Se publicarán intervalos de estas estimaciones; no se promete cobertura fuera de distribución.

Los umbrales son decisiones de este plan, no resultados actuales. Antes de abrir la reserva se
hará una evaluación de precisión estadística con desarrollo: si la matriz no puede distinguir
el efecto mínimo, se fijará otra matriz o se declarará piloto. No ampliar ni cambiar márgenes
después de mirar el test para obtener un pase. Las comparaciones secundarias no rescatan un
resultado principal negativo; si se promueven a principales antes del freeze, se ajustará la
multiplicidad. No es necesario que toda salida tenga efecto positivo.

El éxito de utilidad permite considerar una interfaz de compatibilidad para GALAXY.4 dentro
del dominio validado, inicialmente mediante pruebas en sombra. La calibración marginal por sí
sola no habilita el uso conservador automático: también debe validarse el riesgo seleccionado.
Si sólo gana un modelo sencillo, se conserva ése. Un resultado insuficiente se comunica como tal,
sin entrenamiento indefinido hasta conseguir una victoria.

## 7 Retención interpretable y pruebas de alcance

La prueba histórica de cabezal único sin contexto mezcla olvido con reglas de respuesta
incompatibles. Se conserva su etiqueta y se añade un bloque diagnóstico separado: tres niveles
de relación A/B —coincidente, parcialmente conflictiva e independiente—, cuatro semillas, dos
condiciones de señal de tarea y cuatro piezas prefijadas: **96 contextos** más sus controles.

La señal distingue A de B, no entrega la etiqueta. Se reservará un canal dentro del carrier
para esa información y las reglas de las tareas usarán los restantes; el brazo sin señal tendrá
ese mismo canal constante y la misma arquitectura. Todos los métodos reciben igual información,
parámetros y presupuesto. Este protocolo requiere calibrar de nuevo la capacidad inicial A.

Medir acuerdo de etiquetas en entradas comunes, retención sin actualizar pesos, retorno a A
y reparación en ramas diferentes. No introducir replay sólo para el candidato. La señal humana
de tarea es un control experimental, no routing descubierto. Este bloque no rescata el test
principal ni obliga a que GALAXY.3 resuelva el organismo continuo.

Como desafío opcional posterior, reservar receptores nuevos 24 POST_BODY y 32 PRE_BODY y repetir
un subconjunto cruzado prefijado, sin reajustar el predictor. El presupuesto de ese desafío se
fijará por separado. Texto real, visión, RL, interfaces distintas y cambios de optimizador siguen
siendo validaciones posteriores: no se inferirán de SET/SEQUENCE/GRID procedurales.

## 8 Frontera con GALAXY.3.5 y las fases posteriores

GALAXY.3 entrega la base: embeddings estructurales/funcionales, compatibilidad, incertidumbre,
deduplicación segura y un contrato consultable. No genera bloques nuevos, no cambia las
primitivas, no enseña reglas al genoma ni mantiene crecimiento y poda durante una vida completa.

GALAXY.3.5 comparará esa base con representaciones de dependencias entre primitivas, relaciones
entre módulos y contexto del organismo. Un modelo de paso de mensajes es una opción para
codificar grafos; su traslado a programas GALAXY será una hipótesis evaluada, no una propiedad
demostrada por resultados en otros dominios.
[Gilmer et al., 2017](https://proceedings.mlr.press/v70/gilmer17a.html).

La atención relacional y el refinamiento acotado, por ejemplo 0, 1 o 3 iteraciones, se estudiarán
en esa extensión. AlphaFold ofrece un precedente de representaciones relacionadas y reciclaje
iterativo; aquí interesa ese principio de diseño, no equiparar la biología con programas ni
presuponer la misma eficacia. [Jumper et al., 2021](https://www.nature.com/articles/s41586-021-03819-2).

El atlas actual sólo inserta una pieza cada vez. Las interacciones entre dos módulos requerirán
datos nuevos de pares con controles NOOP, sólo P, sólo Q y P+Q, orden y coste igualados; no pueden
deducirse causalmente de embeddings individuales. Esa ampliación se planificará en GALAXY.3.5.
Atención o refinamiento se adoptarán sólo si justifican su coste frente a alternativas equivalentes.
Los pesos de atención no se presentarán como explicación causal.

GALAXY.4 convertirá necesidad y genoma en parches; GALAXY.4.5 podrá revisar propuestas usando
el evaluador; GALAXY.5 integrará competencia, consolidación, homeostasis y poda. El aprendizaje
de cada nivel tendrá su propia escala y freezes: aquí no se actualizarán simultáneamente todos.

## 9 Secuencia de trabajo y presupuesto

| Bloque | Trabajo futuro | Entrega antes de continuar |
|---|---|---|
| A | Apertura, importación, genealogía, schemas y particiones | Contratos y auditoría sin fugas |
| B | Firmas en sombra y cruce de 288 contextos | Atlas de desarrollo con interacción pieza–tarea |
| C | Baselines, predictor, ablaciones y calibración | Modelo y regla de selección elegidos en desarrollo |
| D | Freeze y 768 contextos prospectivos | Comparación ciega de selección y predicción |
| E | 96 contextos de ambigüedad A/B y análisis | Alcance de retención y límites del evaluador |
| F | Informe, ficha del modelo y decisión | Dominio aprobado, insuficiencias y contrato para GALAXY.4 |

Son **1.152 contextos nuevos planificados** en B+D+E, además de las filas históricas reutilizadas.
Cada contexto implica varios brazos y trayectorias; no equivale a 1.152 actualizaciones ni a
1.152 observaciones independientes. Los controles idénticos se reutilizan con identidad completa.
La referencia prospectiva aporta 24 estructuras reservadas, no miles de descubrimientos nuevos.

En desarrollo se añadirán repeticiones de entrenamiento sobre un subconjunto fijado antes de
ver resultados para estimar ruido, separando semilla de datos, padre e inicialización de pieza.
Su tamaño se congelará en A con la calibración de recursos; no se contarán como nuevos programas.
La primera matriz prospectiva usará una inicialización por contexto como R1.4-R2, y declarará esa
limitación. Si desarrollo muestra que hacen falta más, el cambio se hará antes del freeze de D.

Usar el entorno Mamba `ml-repro-pytorch`. Antes de campañas, benchmark técnico acotado de CPU
y RTX 5090 sobre las cargas reales, eligiendo rendimiento y determinismo, no precisión favorable.
La GPU puede servir a lotes de probes y modelos; la CPU puede seguir siendo mejor para programas
pequeños heterogéneos. No reservar toda la VRAM ni cerrar servicios ajenos automáticamente.

Mantener al menos 6 GiB de VRAM y 12 GiB de RAM libres, 30 GiB de disco y concurrencia limitada
por esas reservas. Sesiones reanudables de dos horas, checkpoints completos cada 16 pasos en
los twins y por época en el predictor, escrituras atómicas y hashes de procedencia. Una pausa
por recursos no cambia la matriz científica. No hay autoarranque ni monitor por este plan.

No se promete duración total sin medir el rendimiento del bloque cruzado y los nuevos probes.
Tras la calibración técnica se publicarán velocidad, ETA y coste total por bloque; si excede
el presupuesto acordado, se revisará el tamaño antes de la evaluación reservada. No repetir
la búsqueda completa de GALAXY.2 ni abrir campañas ilimitadas de mejora de hiperparámetros.

## 10 Entregables y decisión final

La futura implementación creará módulos para contratos de consulta, adaptación del atlas,
genealogía y splits, probes aislados, descriptores, predictores, calibración, selección y evaluación
en sombra. Estarán en `galaxy_3`, separados del código congelado de GALAXY.2.

Los artefactos incluirán manifiestos de datos y apertura, folds, características con procedencia,
modelos versionados, predicciones previas a revelar etiquetas, costes, fallos, resultados completos
y una ficha del modelo que indique dominios admitidos y motivos de abstención. La API prevista
devuelve efectos e incertidumbre, costes exactos, validez dura y recomendación; no ejecuta parches.

Se verificará especialmente neutralidad, rollback de RNG y estado tras probes, reanudación,
ausencia de test en las características, particiones sin duplicados prohibidos, métricas con
denominadores correctos y concordancia entre presupuesto declarado y evaluaciones realizadas.

La fase será valiosa si permite elegir mejor o saber con más precisión cuándo no elegir. Un
evaluador útil puede ser pequeño y reconocer límites. La conclusión distinguirá utilidad de
selección, interacción contextual, calibración, generalización y complejidad del modelo; no los
resumirá en un único pase ni declarará terminado el aprendizaje continuo de Phase 5.
