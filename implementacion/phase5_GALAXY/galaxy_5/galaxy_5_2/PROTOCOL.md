# Protocolo de GALAXY.5.2

## Alcance y unidad experimental

Namespace GALAXY52_CAUSAL_MEMORY_20261024_V1. Dieciséis semillas SET y dieciséis GRID, sin reemplazar contextos difíciles. La unidad estadística es el contexto, no cada ejemplo ni cada rama. Las pruebas técnicas usan identificadores TECH distintos y no se incorporan a las conclusiones. No se modifica ningún archivo histórico sellado.

Este protocolo investiga memoria episódica causal de corto plazo en tareas controladas. No prueba memoria general, superioridad a redes convencionales, RL aprendido, routing sin identificador de tarea, estado entre episodios independientes, ni cierre completo de GALAXY.5.

## Datos y ausencia de atajos

Cada episodio contiene una escritura y una consulta. Hay 1.024 pares de entrenamiento, 256 internos y 512 externos por contexto, con streams independientes. Cada par comparte exactamente todos los datos excepto el signo de la señal inicial; las consultas son idénticas y sus etiquetas opuestas. No hay pérdida de clasificación en la escritura. Entrenar y evaluar sólo la consulta impide diluir el resultado con una primera llamada fácil.

Las entradas son 8 tokens de 48 canales, ruido normal de escala 0,5. El canal 0 inicial es +1 o −1 en SET. En GRID tiene signo opuesto entre la fila superior e inferior de una cuadrícula 2×4: su media global es cero y requiere discriminar posición. El canal 0 desaparece tras escribir. El canal 47 marca escritura (+1), consulta (−1) o demora (0); no indica la etiqueta. Los otros datos son iguales entre gemelos. Las demoras 1, 2 y 4 contienen respectivamente 2, 3 y 5 llamadas, con distractores independientes del objetivo.

La API de entrenamiento admite únicamente train, inner y recovery. El auditor genera outer después del sello. Los generadores procedurales no son un secreto criptográfico; el aislamiento impide leer resultados externos, fixtures humanos, archivos históricos de entrenamiento y código del auditor desde el proceso científico.

## Organismo y fábrica

Se reutiliza Organism de 5.0: cuerpo residual 48→16→48, cabezas y gates por tarea, estado privado por rama, sitio PRE_BODY. A se entrena 256 actualizaciones sobre un ancla lineal nueva; se informa si supera 85% interno. **No se instala una rama P inicial**: así todo estado de B procede de la pieza evaluada y NOOP es un control realmente sin memoria. Ésta es una simplificación nueva y declarada respecto de 5.1.

Por contexto: 128 programas válidos y únicos, raíces aleatorias G1 con 768 parámetros nominales antes de mutaciones y 0/1/2/4 ediciones M1. Se mantienen los límites físicos anteriores, incluidos 3.072 parámetros por pieza y 9.200 por organismo. No se introduce ningún motivo de memoria escrito por una persona.

El menú contiene cuatro programas elegidos uniformemente entre los que muestran transmisión causal de entrada→estado→salida en sondas sin etiquetas, cuatro uniformes entre los 124 restantes y NOOP. Se registran todos los candidatos, rechazos, trazas y probabilidades marginales. Esto es un sesgo explícito de cobertura de mecanismos, **no descubrimiento sin prioridades humanas**. No se cambia el menú después de observar entrenamiento. Si faltan cuatro programas vivos, se registra un fallo; no se genera otra semilla. Los programas pueden repetirse entre contextos; no hay entrenamiento de un predictor entre ellos ni afirmación de generalización a estructuras nunca vistas.

## Entrenamiento y elección

Cada uno de los nueve candidatos parte del mismo checkpoint A; la rama se inserta con gate cero, inicialización determinista por programa y el mismo stream de episodios. Se congela el cuerpo y se entrena la nueva cabeza, su ruta y la nueva pieza. AdamW: lr 0,0007, decay 0,00008, clip 3, batch 32. Cada candidato recibe 2.048 actualizaciones con lecturas internas en 128, 512, 1.024 y 2.048; SHORT usa el punto 128 de la misma trayectoria, LONG el final. No hay early stopping ni selección externa.

Se elige por precisión de consulta interna; desempate por menos parámetros y hash. SIZE toma la pieza válida de menor tamaño, UNIFORM una pieza válida uniformemente, NOOP ninguna. SHORT y LONG pueden elegir NOOP. Se contabiliza el entrenamiento exhaustivo como coste de generación de evidencia: no se afirma que LONG sea un controlador de bajo coste. Los fallos no finitos se registran y no reciben una nueva inicialización favorable.

Cinco trayectorias por contexto continúan hasta C, una tarea lineal independiente: cabeza clonada de A, cuerpo y piezas anteriores congelados, 512 actualizaciones. La poda intenta retirar Q1 y exige, en cada tarea A/B/C, caída de precisión ≤0,5 pp y aumento de pérdida ≤0,02. Se informa también qué decidiría proteger sólo C, sin ejecutar esa política como un ensayo adicional. Se conserva rollback exacto y archivo recuperable. Esto comprueba protección explícita, no poda aprendida.

## Intervenciones causales

En inferencia con pesos inmutables:

- Intacto: estado de su propio episodio.
- Reset: estado vacío en cada llamada; los pares obligan exactamente a 50% en la consulta.
- Permutación: estado previo a consulta permutado entre 128 episodios de evaluación; puede incluir coincidencias. RNG fijo, sin usar etiquetas.
- Intercambio: se usa el estado del gemelo con señal contraria y consulta idéntica. Se verifica igualdad exacta con sus logits y se cuenta la respuesta respecto de la etiqueta donante. No es una réplica estadística independiente de la precisión intacta.
- Sham: clonar el mismo estado debe conservar exactamente los logits.

La variante RESET_TRAIN recibe la pieza elegida por LONG y las mismas 2.048 actualizaciones, eliminando estado durante entrenamiento. Es una ablación del mecanismo en la pieza seleccionada, no una búsqueda independiente igualada. CURRICULUM repite desde A con la misma pieza y presupuesto: primeras 512 actualizaciones con demora 1; después alterna 1 y 2. Se evalúan ambas en demoras 1, 2 y 4; demora 4 nunca se entrena.

## Puente y control convencional

ORIGINAL y ORIGINAL_NOOP se entrenan desde A durante 1.024 actualizaciones en SET_EPISODIC o GRID_EPISODIC de la arena existente, con pérdida media de sus dos llamadas. Se informa específicamente la segunda llamada, reset y diferencia pareada frente a NOOP. No se presenta el resultado controlado como mejora numérica directa sobre 5.1: cambian datos, objetivos, ramas y presupuesto.

Después del sello, el auditor entrena un GRU humano convencional durante 2.048 actualizaciones con el mismo stream: media de tokens y 16 unidades para SET; vector espacial completo y 4 unidades para GRID. Sólo comprueba aprendibilidad, no participa en selección ni en la fábrica. Se informan parámetros y costes; no se proclama igualdad de MAC ni arquitectura.

## Daño y recuperación

Sobre LONG después de C: retirar Q1, medir daño interno, reactivar exactamente y verificar restauración. Es recuperación transaccional de un archivo, no regeneración aprendida. Sólo contextos con caída ≥10 pp se consideran lesionados elegibles para estudiar reaprendizaje.

Se sustituye después Q1 por la misma estructura recién inicializada, con gate cero, y se permite entrenarla junto con cabeza/ruta B. Comparación: una copia desde el checkpoint A, misma estructura e inicialización nueva y mismo stream recovery, 512 actualizaciones; mediciones 0/32/64/128/256/512. Objetivo personal: precisión interna intacta previa menos 1 pp. Fracasos se censuran, no se omiten. El segundo control se llama FRESH_FROM_A, no entrenamiento íntegramente desde cero. Se informa conservación antes de esta reparación; no se presupone que reparar B preserve C.

## Estadística y decisión

Por familia, intervalos bootstrap pareados de 10.000 remuestreos de sus 16 contextos. Todos los cambios de precisión se calculan primero como diferencias de conteos enteros y luego se dividen. Las consultas externas emparejadas tienen denominador 1.024; las originales 512. No se cambia el número de remuestreos si un resultado es limítrofe.

El criterio principal debe cumplirse **en ambas familias** para LONG:

1. Precisión media externa de consulta ≥80% y al menos 12/16 contextos ≥80%.
2. Límite inferior del IC95 de la caída por reset y por permutación >10 pp.
3. Límite inferior del IC95 de conservación B después de C ≥−2 pp.
4. Al menos 90% de los 144 candidatos por familia completan; invariantes de reset, sham e intercambio exactos.

Se informan todos los controles y la precisión de A y C. Las comparaciones entre selectores, currículo, puente, GRU y recuperación son secundarias, sin corrección de multiplicidad; no permiten declarar superioridad general. El techo del menú externo se calcula sólo retrospectivamente como diagnóstico y no como política desplegable.

Si el menú contiene piezas útiles pero LONG no las elige, el problema es selección. Si ni el menú las contiene y el GRU sí resuelve, la prioridad es fábrica, entrenamiento o interfaz. Si se recuerda una llamada pero no demoras mayores, el resultado es memoria corta, no conservación temporal robusta. Un resultado positivo permite planificar el siguiente ensayo; no autoriza cerrarlo todo ni pasar automáticamente a Phase 6.

## Durabilidad y recursos

Entorno ml-repro-pytorch. Benchmark CPU/CUDA previo, hasta 12 trabajadores CPU si son más eficientes. Checkpoint atómico cada 32 actualizaciones, estado del optimizador y RNG, dos generaciones y reanudación exacta a frontera de episodio. Se reservan 12 GiB RAM y 30 GiB disco. Máximo de sesión 7.200 segundos, parada reanudable; no se detienen procesos ajenos ni se reinicia vLLM. El protocolo, fuentes y dependencias quedan sellados antes de los contextos científicos. El sello final incluye documentación, checkpoints y resultados.
