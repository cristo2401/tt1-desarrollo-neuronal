# GALAXY.3 R1 Selección contextual y protección de capacidades

Fecha: 15 de octubre de 2026. Revisión autorizada para mejorar GALAXY.3, sin avanzar a GALAXY.4.
V1 queda intacta y su reserva pasa a ser desarrollo. No vuelve a llamarse test ciego.

## Hipótesis y matriz

R1 estudia si aprender ordenaciones y observar estructura, posiciones e interferencia mejora
la elección de piezas, y si un perfil de protección puede actuar sin el daño de V1. No cambia
AdamW, DSL, morfismos, duración de adaptación ni controles estáticos.

Se generan programas con el muestreador tipado existente, sin motivos humanos ni selección
por resultados. Por layout se equilibran cuatro estratos: con/sin parámetros y con/sin lectura
de estado. Se excluyen hashes y firmas de operaciones ordenadas de toda la fábrica fuente;
las firmas ignoran anchos/desplazamientos y no certifican equivalencia matemática completa.
No hay mutación de padres usados: son muestras nuevas de la gramática. Se registran rechazos,
probabilidad del muestreador original y condición de aceptación; no se inventa una propensión
condicional exacta después de los filtros. Máximo ocho genes y 100.000 propuestas por estrato.

- Desarrollo: 72 piezas, 24 por layout, ocho por fold/layout; tres folds con familias y semillas
  disjuntas. Cuatro tareas compatibles, dos semillas por fold y dos receptores: 1.152 contextos.
- Calibración: 24 piezas de otras firmas, dos semillas nuevas, cuatro tareas y dos receptores:
  384 contextos, 48 decisiones y 24 celdas mecanismo–semilla.
- Reserva: 24 piezas adicionales, cuatro semillas nuevas, cuatro tareas y dos receptores:
  768 contextos, 96 decisiones y 48 celdas mecanismo–semilla.
- Reutilización: 1.056 contextos cruzados V1, sólo como ajuste complementario. El histórico
  original de programas casi siempre asociados a una tarea no se agrega de nuevo como etiquetas.

Los receptores son 16 PRE_BODY y 32 POST_BODY. A/B tienen 256 pasos y retorno/reparación 128.
Se mantienen dominio A≥85%, lesión≥10 pp y precisión dañada≥52%. Menos de 90% de padres de
desarrollo calificados detiene la apertura de la reserva. Fallos no sustituyen candidatos.
Un fallo numérico posterior, en estado/retorno/reparación, no borra una adquisición B válida
ni puede influir retroactivamente en la selección; se enmascara sólo el diagnóstico fallido.

## Representación y aprendizaje

Se conserva la representación V1 como ablation. R1 añade orden y atributos de genes,
referencias hacia atrás, correlaciones por posición y retardos, y probes en clones: respuesta
a gates pequeños, gradientes de A/B en el receptor y en el gate, normas y alineación. No se
realizan pasos de optimización para obtener características. Sólo 64 ejemplos de soporte A/B;
nunca paneles finales, nombres de tareas, hashes, método de búsqueda ni categoría de selección.
El RNG, pesos, gradientes y estado del receptor se preservan.

Se comparan regresores de árboles con base V1, recursos/programa y representación rica, y
rankers lineal/MLP de pares dentro del mismo contexto, incluyendo NOOP. El ranker aprende
preferencias con diferencias mayores de 0,5 pp; una regresión auxiliar sigue estimando los seis
efectos. NOOP conserva contexto pero tiene identidad explícita y efectos cero conocidos.
El principio de comparar pares tiene precedente en RankNet; su utilidad aquí se prueba, no se
supone: https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/

Los folds de validación contienen ocho piezas por pool, no dos: elegir dos no revela todas.
Todos los modelos y baselines se seleccionan por precisión exterior de la política en desarrollo,
tras elegir con el panel interno entre hasta dos candidatos y NOOP. MAE es secundario.
Se comparan uniforme, tamaño ascendente/descendente, V1 congelada, árbol V1 reajustado y programa
sin contexto. El baseline principal se fija por utilidad de decisión, no por cercanía a cero.

Búsqueda acotada: árboles de profundidad 4/8, ranker lineal y MLP de ancho 64, representación
base/rica y sin probes de gradiente. Rankers: 200 épocas, AdamW 0,002, clip 3, semilla fijada;
checkpoints cada época. Ningún resultado reservado permite elegir o repetir configuraciones.

## Protección e incertidumbre

Adquisición ordena por score de beneficio. El perfil balanceado ordena por beneficio previsto
menos λ por daño previsto que exceda 1 pp; λ∈{0,5;1;2;4} se elige en desarrollo. La decisión
interna balanceada exige mejora B>0,5 pp y retención adicional A≥−1 pp. Es una restricción
experimental, no un nuevo algoritmo de preservación del fenotipo.

Calibración separada con 24 familias: residuos máximos por celda de datos y cuantiles nominales
90%. Se informa ancho/cobertura, sin garantía OOD. Sólo se informa calibración episódica si hay
al menos ocho celdas disponibles. El perfil conservador añade límites inferiores favorables y
distancia al soporte; si vuelve a abstenerse, se declara falta de utilidad. El balanceado permite
estudiar el compromiso sin fingir que esos intervalos ya certifican seguridad.

## Test y criterios

Predicciones, modelos, reglas y catálogo se sellan antes de adaptar la reserva. La elección sólo
lee archivos internos y se guarda antes del análisis exterior; cada política tiene hasta dos
adaptaciones. El auditor evalúa el pool completo por separado. Una primera recomendación sin
adaptaciones reveladas se evalúa como diagnóstico independiente.

Criterio principal: ganancia B ≥1 pp frente al baseline seleccionado por utilidad, con límite
inferior bootstrap jerárquico 95%>0. Además se exige superioridad frente a uniforme para declarar
mejora robusta de selección (ambos requisitos conjuntos). Receptores promediados por celda;
20.000 remuestreos de mecanismos y semillas. Condicional al catálogo; no prueba externa.

Se informan comparación con V1 sobre los mismos contextos, ranking, primera recomendación,
regret, costes, controles estáticos, retención, reparación y memoria. Para protección se exige
actividad en al menos veinte celdas, beneficio B positivo y daño >1 pp en como máximo 10% de
aceptaciones; se publica su incertidumbre. No se concede autonomía, aun si un criterio pasa.
Una reserva negativa no se rescata cambiando márgenes, pool, hiperparámetros o semillas.

## Reproducibilidad

Mamba existente, hasta doce trabajadores CPU y márgenes de RAM/disco de V1. Se reutiliza el
benchmark técnico CPU/CUDA de V1; no se cierran servicios. Sesiones de hasta dos horas, checkpoints
cada dieciséis pasos y por época del ranker, resultados inmutables y locks. Se congela esta
revisión antes de nuevos entrenamientos y otro manifiesto antes de la reserva. No hay autoarranque.
