# Responsabilidades de primitivas compatibilidad y homeostasis

Acuerdo del 15 de octubre de 2026: evaluar por separado el material de construcción, la
calidad de los modelos construidos y el control del aprendizaje continuo. Conservar A mientras
se aprende B es una meta del organismo, no una obligación universal de cada primitiva o pieza.

| Nivel | Qué debe aportar | Qué no demuestra por sí solo |
|---|---|---|
| Primitivas y DSL | Operaciones expresivas, componibles, tipadas y ejecutables bajo contratos | Precisión, memoria útil o ausencia de olvido |
| Programas y fábrica | Composiciones que puedan aprender mecanismos útiles con costes medidos | Que toda composición aleatoria sea buena o que una pieza sirva para todas las tareas |
| GALAXY.3 compatibilidad | Estimar utilidad contextual, coste, interferencia e incertidumbre; mejorar la selección | Regular por sí sola toda la vida del organismo |
| GALAXY.4 ADN | Convertir necesidad, genoma y contexto en parches concretos y reversibles | Homeostasis continua ya resuelta |
| GALAXY.5 homeostasis | Gestionar ramas, aislamiento, competencia, memoria, consolidación y poda | Que cualquier daño pueda corregirse sin coste ni información |

Una pieza que mejora B y empeora A puede ser útil: quizá deba entrenarse en una rama aislada,
reutilizarse en otro receptor o aceptarse cuando B tenga prioridad. La compatibilidad debería
advertir ese efecto; la decisión depende de necesidades y restricciones explícitas. Tampoco
conviene aprobar una pieza sólo porque no hace daño: puede ser completamente inerte.

El objetivo de las primitivas no es una función de pérdida A/B. La calidad emerge de su
composición, arquitectura, datos y entrenamiento. Para estudiarla conviene comparar modelos
desde cero y modelos implantados en receptores aprendidos, frente a controles de capacidad y
cómputo. Se conservan especialización y resultados negativos en el atlas.

## Tres significados que no deben confundirse

1. **Seguridad de ejecución:** tipos correctos, causalidad, límites, finitud, checkpoints,
   inserción neutral y rollback. Sigue siendo exigible ahora.
2. **Robustez del modelo:** desempeño fuera del ajuste, repetibilidad entre semillas y respuesta
   a perturbaciones definidas. Cada afirmación debe indicar la prueba realizada.
3. **Conservación continua:** mantener o recuperar capacidades a lo largo de tareas. Su control
   se integra en las etapas posteriores, aunque sus efectos se midan desde GALAXY.3.

Neutralidad antes de entrenar no implica conservación después de entrenar. La buena precisión
en B tampoco demuestra atención, convolución o memoria causal: esas capacidades requieren
intervenciones y tareas que permitan identificarlas.

## Consecuencias para las revisiones

El resultado principal de R1 ya seleccionaba por B sin penalizar A. Su ranking débil no queda
explicado únicamente por una exigencia de conservación. Se mantienen intactos los resultados y
criterios históricos; no se convierte un fallo en un pase cambiando retrospectivamente el objetivo.

R2 estudia vecindarios funcionales, modelos desde cero y transferencia, con inicializaciones
repetidas. A es diagnóstico y objetivo de predicción, no veto universal. Su piloto permite
mejorar el atlas y preparar una confirmación posterior; no autoriza un ADN autónomo.

Para evaluar la transición hacia GALAXY.4 importará que compatibilidad proporcione información
útil y suficientemente fiable bajo un presupuesto, con límites y verificación externa claros.
No se exigirá que GALAXY.3 haya resuelto por sí sola toda la homeostasis de GALAXY.5.
