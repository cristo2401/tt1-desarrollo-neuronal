# GALAXY.3.5 — implementación y resultados del piloto

15 de octubre de 2026. **Piloto y diagnóstico de desarrollo terminados; no es el
cierre confirmatorio de toda la fase.** Se ejecutó el punto de decisión previsto
antes de abrir una campaña principal. Los resultados y modelos anteriores se conservaron.

## Conclusión principal

Las parejas de primitivas permiten mejoras locales y repetibles de adquisición.
Sin embargo, en esta distribución **no hay evidencia de que atención o refinamiento
seleccionen mejor que una regla sencilla por tamaño**. El mejor comparador aprendido
de la escalera inicial, ridge, queda muy cerca de esa regla, sin superarla.
La interacción entre piezas existe, pero es menor que otros efectos de capacidad.

Esto justifica la infraestructura y una revisión focalizada del diseño; no justifica
promover una red relacional por ser más compleja. Tampoco desacredita la expresividad
de las primitivas ni exige que ellas resuelvan solas la conservación futura.

## Qué se implementó y ejecutó

| Componente del plan | Estado de esta entrega |
|---|---|
| Carrier P/Q, dos sitios a ancho 16, gates y estado aislado | Implementado y probado |
| Inserción neutral, rollback, reanudación de optimizador/RNG | Implementado y probado, incluida interrupción dentro de episodio |
| IR físico tipado, aristas dirigidas/puertos/estado, features sin IDs | Implementado; se reutiliza el núcleo certificado, no se cambia la DSL |
| Piloto F factorial y controles incrementales | Ejecutado completo |
| Encoders, atención 0/1/3, ablaciones y controles sencillos | Ajustados y evaluados en desarrollo |
| Profundidad sin atención y sin pesos compartidos | Anexo explícito añadido y ejecutado |
| Memoria causal, ablación de gate y retorno a A en clones | Panel diagnóstico ejecutado |
| P establecida, congelada/plástica | Contrato y pruebas técnicas; campaña E pendiente |
| Consulta de modelos | Sombra de desarrollo; sin despliegue automático |
| Colección principal, calibración/OOD y reserva nueva | Pendientes, no simuladas ni declaradas completadas |

El catálogo tiene 60 raíces independientes en doce bloques de cinco, tres layouts
SET/SEQUENCE/GRID, dos mecanismos por layout, dos semillas de datos, dos
inicializaciones y dos sitios. Son **192 pools y 3.648 trayectorias de adaptación**:
1.920 brazos centrales y 1.728 estáticos. PARAM y MAC coincidieron en estos controles;
sus trayectorias se deduplicaron y no se cuentan como dos observaciones independientes.

Los 48 padres A superaron la cualificación; el mínimo fue 91,21 %. Cada adaptación
llegó a 512 updates con mediciones a 64/256/512, sin fallos numéricos registrados.
Los twins comparten padre, datos, inicialización y stream. P es fija al seleccionar Q;
«no añadir Q» significa P, no el NOOP global.

## Adquisición, capacidad e interacción

Resultados descriptivos a 256 updates sobre los 192 pools. `pp` significa puntos
porcentuales; los intervalos agrupan bloques y réplicas compartidas, no filas aisladas.

| Contraste en B | Diferencia |
|---|---:|
| Media de una Q añadida, frente a P | +0,428 pp |
| Interacción factorial media `PQ − P − Q + NOOP` | +0,067 pp |
| Magnitud absoluta media de interacción | 0,290 pp |
| Política uniforme con dos pruebas, frente a P | +1,026 pp; IC descriptivo [0,402; 1,746] |
| Política por tamaño con dos pruebas, frente a P | +2,024 pp; IC descriptivo [0,805; 3,462] |
| Techo retrospectivo observado del pool, frente a P | +2,322 pp; no es una política implementable |
| Pareja primitiva frente al estático incremental por parámetros, media de candidatos | −1,633 pp |

Hay 46 de 384 celdas candidato/contexto con ganancia >0,5 pp en ambas inicializaciones,
distribuidas en nueve bloques. No son 46 linajes independientes ni una tasa confirmatoria.
La regla por tamaño captura buena parte de la oportunidad, especialmente en SET.

El horizonte importa: a 512 updates, la política uniforme queda en +0,357 pp y
la de tamaño en +0,693 pp frente a P; la media de añadir cualquier Q pasa a −0,148 pp.
Una ventaja temprana no demuestra mejor resultado final. No se eligió un horizonte
distinto para rescatar cada modelo: los evaluadores se ajustaron al principal de 256.

## ¿Aprendió algo útil el evaluador?

Se ejecutaron inicialmente doce configuraciones, tres folds y tres semillas: 108 ajustes.
La evaluación retiene bloques enteros **y** un stream distinto al de ajuste. Cubre
96 pools de la réplica de datos 1: no es la misma población que la tabla anterior.
Cada política neural es un ensemble declarado de tres miembros. Todas usan dos
pruebas candidatas y el control P, con elección por B interno y evaluación por B exterior.

| Política OOF de desarrollo | B frente a uniforme | B frente a tamaño |
|---|---:|---:|
| Aditiva | +0,098 pp | −0,448 pp |
| Ridge | +0,529 pp | −0,017 pp |
| Árbol pequeño | +0,202 pp | −0,344 pp |
| MLP | +0,345 pp | −0,201 pp |
| Paso de mensajes | +0,349 pp | −0,197 pp |
| Atención, sin reciclajes adicionales | +0,404 pp | −0,142 pp |
| Atención, un reciclaje | +0,331 pp | −0,215 pp |
| Atención, tres reciclajes | +0,330 pp | −0,216 pp |
| Profundidad sin atención, pesos compartidos | +0,402 pp | −0,143 pp |
| Profundidad sin atención, pesos independientes — anexo | +0,451 pp | −0,095 pp |

Las tres ablaciones restantes están en `learning/results.json`; tampoco superan
la regla por tamaño. El IC descriptivo de ridge frente a tamaño es [−0,044; +0,011] pp;
el de atención sin reciclajes, [−0,326; +0,008] pp. No se interpreta un intervalo
que incluya cero como equivalencia, ni se proclama un ganador entre muchas comparaciones.

El árbol tiene menor MAE marginal que los modelos de atención, pero peor utilidad
de selección. Tres reciclajes mejoran el MAE respecto de cero reciclajes en este
piloto, sin mejorar la selección. **Predecir valores mejor y elegir mejor no son
la misma pregunta.** Las observaciones OOF siguen siendo datos de desarrollo y sólo
hay un stream retenido por mecanismo; los intervalos no cubren toda variación posible.

La auditoría detectó que el primer control de profundidad compartía pesos. Se
conservó y se añadió un control realmente independiente, registrado en el
[anexo](./DEPTH_CONTROL_ADDENDUM.md), sin cambiar resultados anteriores.
Total final: **13 configuraciones y 117 ajustes**, dentro del techo del plan.

## Memoria y retorno a A

Panel prefijado: 24 contextos episódicos, diez brazos centrales, checkpoint 256.
Se ejecutaron 240 retornos a A de 128 updates y 1.770 evaluaciones de estado.
Los clones conservaron intactos sus donantes. No hay estáticos de retorno;
estos datos no justifican superioridad de recuperación frente a todos los estáticos.

De 240 checkpoints, 126 comprometían algún estado y 114 no. Para los aplicables,
la diferencia media de precisión de la **segunda llamada** natural frente a reset fue:

- Intervenir P: +0,065 pp, 60 casos.
- Intervenir Q: +0,120 pp, 88 casos.
- Intervenir ambos: +0,275 pp, 22 casos.

Frente al promedio de ocho permutaciones, las diferencias son respectivamente
+0,061, +0,378 y +0,442 pp. Los casos comparten bloques y brazos; no son muestras
independientes. No hay una conclusión de memoria general a partir de estas medias.
Los estados ausentes se registran como no disponibles, no como efecto cero.

Hay dos límites concretos que requieren atención:

1. Treinta programas eran sensibles a un estado externo inyectado, pero sólo once
   tenían `WRITE_STATE`; diecinueve eran lectores sin escritura. Sólo dos piezas P
   escribían. Esa prueba universal detecta sensibilidad, no aprendizaje temporal efectivo.
2. Una rama que al iniciar sólo devuelve la identidad puede no obtener gradiente
   para abrir su gate, porque la neutralidad impide comprometer estado mientras
   está cerrado. Existe una prueba mínima que reproduce el caso. No se alteró esa
   semántica después de obtener etiquetas ni se ocultó mediante precalentamiento.

Al volver a A, la media pasa de 67,09 % a 92,74 % tras 128 updates; B cae de
60,36 % a 49,73 %. NOOP también recupera aproximadamente 92,74 % en A.
Por tanto, hay reaprendizaje de A y pérdida de B, **no una ventaja demostrada de
memoria estructural o conservación de las parejas**. No se usa este resultado
como veto universal de adquisición: es una capacidad distinta para las fases posteriores.

## Coste, integridad y reproducibilidad

Se utilizó Mamba `ml-repro-pytorch`, sin crear otro entorno. El benchmark de las
piezas pequeñas favoreció CPU sobre CUDA; la colección utilizó doce workers CPU
y terminó en 322,44 segundos. Los ajustes neurales usaron la RTX 5090.
La colección principal hizo 1.867.776 updates; los retornos sumaron otros 30.720.
El atlas, modelos y diagnósticos ocupan aproximadamente 2 GiB en esta entrega.

Por miembro, los evaluadores iniciales asignan hasta 47.091 parámetros. La auditoría
publica también los activos: atención-0 usa 38.547; no se finge igualdad contando
la celda de reciclaje inactiva. Atención-1/3 usa los 47.091. El control independiente
usa 70.899. Un ensemble contiene tres miembros y su coste se cuenta como tal.

En inferencia de cuatro candidatos, un miembro de atención-0 tarda aproximadamente
0,317 ms CPU / 0,569 ms CUDA; atención-3, 0,442 / 0,792 ms. Es una medición corta,
sin probes ni transferencias, no tiempo extremo a extremo ni prueba de GPU óptima.
No se mantuvo VRAM ocupada como objetivo.

Pasan **42 pruebas de GALAXY.3.5** y **168 regresiones de GALAXY.3-R3**. Se verificaron
94.251 archivos registrados de V1/R1/R2/R3 sin cambios. Hay hashes de fuentes,
catálogos, paneles, modelos y splits; checkpoints atómicos y prueba de reanudación
exacta de parámetros, momentos de AdamW, curvas y RNG. Los datos originales no se borraron.

## Decisión de esta entrega

La base técnica y el piloto están terminados. **No está terminada toda GALAXY.3.5**:
faltan las colecciones principales F/E, calibración, desafío OOD validado, referencia
histórica compatible y test reservado. No hay procesos dejados corriendo ni
servicios persistentes. No se habilita despliegue, cabeza de reparación o avance
automático a GALAXY.4.

El siguiente paso recomendado está en [NEXT_GATE.md](./NEXT_GATE.md): una revisión
acotada del catálogo/arranque de memoria, con presupuesto y criterios fijados antes
de nuevas etiquetas. La campaña principal necesita confirmar su alcance y presupuesto
posterior al piloto, tal como pedía el plan; no se inicia sólo para buscar un resultado favorable.
