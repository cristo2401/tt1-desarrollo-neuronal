# GALAXY.3 R2 Piloto de calidad funcional y compatibilidad

15 de octubre de 2026. Revisión nueva autorizada por el usuario. V1 y R1 no se modifican ni
se reinterpretan como gates aprobados. Este piloto de desarrollo no abre GALAXY.4.

## Responsabilidades y pregunta

Las primitivas constituyen un lenguaje de mecanismos; una suma o una lectura de estado no
tiene por sí misma el objetivo de aprender B conservando A. Los programas y su entrenamiento
deben producir capacidades útiles. Compatibilidad debe estimar qué encaja, dónde, con qué
efecto y coste. ADN y homeostasis deciden parches y gestión de interferencia en etapas posteriores.

R2 separa calidad del modelo y conservación. Aprender B es el objetivo de selección; A se mide
como consecuencia, sin penalización ni veto. La inserción inicialmente neutral, los tipos, los
presupuestos y el rollback siguen siendo contratos duros. Neutralidad inicial no promete ausencia
de olvido después de entrenar. Robustez significa aquí repetibilidad, estabilidad numérica y una
prueba de perturbación declarada, no conservación universal ni robustez adversarial certificada.

Esto no explica retrospectivamente todo R1: su política principal ya elegía exclusivamente por B.
Los perfiles de protección sí añadían restricciones. El ranking de adquisición sigue pendiente.

## Programas y matriz

Se generan doce raíces nuevas, cuatro por layout SET/SEQUENCE/GRID, con el muestreador tipado
existente. Cada raíz tiene tres mutaciones locales de un paso: 48 programas en doce linajes.
Raíces de 4–8 genes, hijos de hasta nueve; mezcla equilibrada por layout de raíces con/sin
parámetros y con/sin lectura de estado. No se introducen motivos humanos sellados.

Hashes y firmas históricas de la fábrica y R1 quedan excluidos. Cada hijo debe diferir de las
otras tres piezas en probes universales con dos inicializaciones, entrada aleatoria, estado
natural y estado aleatorio; distancia relativa mínima 1e−4. Es filtrado funcional sin etiquetas
de tareas, no selección por eficacia ni equivalencia matemática certificada. Se guardan linaje,
traza y rechazos; la propensión condicional filtrada es desconocida. Máximo 50.000 propuestas
por raíz/vecindario. Una raíz inerte puede permanecer como ejemplo negativo.

Cada programa se evalúa en cuatro mecanismos de su layout, dos semillas de datos propias de su
fold, dos inicializaciones, dos receptores (16 PRE_BODY, 32 POST_BODY) y dos regímenes:

- Scratch: receptor aleatorio, entrenamiento únicamente en B.
- Transfer: el mismo receptor aprende A durante 256 pasos antes de entrenar B.

Total: **3.072 contextos**, 768 decisiones potenciales con cuatro candidatos y NOOP por pool.
Cada contexto comparte datos/semillas/calendario con NOOP y controles estáticos activos igualados
por parámetros y MAC lógicos. Controles coincidentes se ejecutan una sola vez. A/B usan 256
actualizaciones AdamW; no se cambian tasas ni DSL. Checkpoints cada dieciséis pasos.

Scratch sigue usando el carrier 8×48: es una comparación de modelos compuestos desde cero,
no generación libre de una arquitectura completa. Las doce tareas siguen siendo procedurales.

## Mediciones

Se extraen características antes de adaptar B. Sólo soporte de 64 ejemplos A/B, propiedades
del programa, receptor y probes sin pasos de optimización. Se mantienen las representaciones
básicas y ricas de R1, añadiendo probes compactos de actividad y sensibilidad del programa.

Se registran precisión B interna/final, curva y AUC, retención de A sólo en transfer con ancla
calificada, parámetros/MAC, tiempo, fallos y uso causal de estado. Prueba secundaria de ruido:
añadir gaussiano σ=0,1 a B final manteniendo etiquetas y resets; mide sensibilidad en esa prueba,
no asegura que la transformación preserve la regla generadora. Nunca informa la selección.

Las dos inicializaciones se comparan con los mismos datos para medir repetibilidad. Los
contrastes hijo−raíz y candidato−controles se mantienen pareados. No se sustituyen fallos.
Una inestabilidad en un diagnóstico secundario no borra un resultado principal válido.

## Selección exploratoria y límites

Cuatro folds separan linajes completos y semillas de datos. Cada fold tiene tres linajes nuevos,
uno por layout, con cuatro opciones por pool. Se comparan árboles de 64 estimadores, profundidad
4/8, con características básicas, compactas funcionales o representación rica; además, ranking
lineal por pares sobre las compactas (200 épocas AdamW, lr 0,002, weight decay 0,01, clip 3).
Los pares se forman dentro de un mismo pool, sólo con diferencias B mayores de 0,5 pp.

Reglas de referencia: uniforme, tamaño ascendente/descendente y NOOP. Todas las políticas pueden
consultar dos adaptaciones internas y eligen por B, nunca por A. Primera recomendación y ranking
se informan aparte. Los costes de probes y aprendizaje no se ocultan bajo igualdad de top-k.

La validación cruzada es exploratoria. Elegir el mejor modelo y citar su misma validación no
constituye un test independiente; por eso este piloto no tiene gate confirmatorio ni promueve
un selector. No se reentrena un ganador para desplegarlo. Una campaña posterior deberá reservar
nuevos linajes y datos y fijar sus criterios antes de conocer resultados.

Se informa evidencia por régimen/layout, estabilidad entre inicializaciones, oportunidades y
separación entre variación funcional y ruido. Ninguna pieza está obligada a mejorar todas las
tareas. Un modelo de compatibilidad debería identificar esa especialización, no eliminarla.

## Ejecución

Entorno Mamba existente, hasta doce trabajadores CPU, reserva de 12 GiB de RAM y 30 GiB de disco.
Se conserva la elección CPU del benchmark técnico previo para estos carriers pequeños. Sesiones
de hasta dos horas, checkpoints reanudables y resultados inmutables. Las etapas son catálogo,
freeze, padres, probes, controles, candidatos y análisis. No hay autoarranque ni salto de fase.
