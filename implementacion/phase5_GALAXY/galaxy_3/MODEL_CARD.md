# Ficha del evaluador GALAXY.3 V1

## Identidad y uso previsto

Modelo local: `artifacts/v1/learning/learned/model.json`, sellado en `reserved_freeze.json`.
ExtraTrees de 64 árboles, profundidad máxima 6, seis regresiones con máscaras independientes.
Las MLP ensayadas no fueron seleccionadas. Objetivo: investigación y pruebas en sombra de piezas
existentes, no generación, crecimiento online ni decisiones autónomas.

## Dominio observado

Carrier CPU con ocho tokens y 48 canales; layouts procedurales SET, SEQUENCE y GRID. AdamW,
256 pasos de adquisición, 128 de retorno y reparación. Receptores 16 PRE_BODY, 16 POST_BODY y
32 POST_BODY en desarrollo; 16 PRE_BODY y 32 POST_BODY en reserva. Padres previamente aprendidos.
Una sola pieza candidata por inserción. No hay validación en texto real, visión, RL, otros tamaños
de entrada/salida, otros optimizadores o combinaciones de dos módulos.

## Entradas y salidas

Recursos y operaciones verificadas, ancho y lugar de inserción, 64 ejemplos de soporte A/B,
probes funcionales aislados. Los nombres de tarea, semillas, hashes y categoría de búsqueda no
entran en el modelo principal. Los diagnósticos de lesión sólo alimentan la cabeza de reparación.

Salidas: delta de B, retención de A, AUC de retorno, AUC de reparación y efectos episódicos de
permutar/resetear estado. Intervalos marginales de desarrollo nominalmente al 90%, más distancia
al soporte. Las salidas episódicas no tienen calibración suficiente. La verificación dura y los
recursos son calculados, no sustituidos por una predicción neuronal.

## Limitaciones medidas

- MAE B en reserva: 2,448 pp; primera recomendación: −1,132 pp frente a NOOP.
- Selección con dos comprobaciones: +1,187 pp frente al baseline fijado, pero sólo +0,271 pp
  frente a uniforme, sin diferencia concluyente en este último contraste.
- La política de adquisición pierde 6,703 pp adicionales de retención; 60/64 decisiones
  aceptadas exceden el umbral de daño adicional de 1 pp.
- Cobertura B 84,77% para intervalos nominales 90%; radio de retención muy amplio.
- El perfil conservador no acepta ninguna decisión: sin evidencia de utilidad ni de seguridad
  entre decisiones aceptadas. No se permite autonomía aunque una consulta individual sea elegible.
- Genealogía y datos muy agrupados; sólo tres grupos históricos por layout y 24 piezas reservadas.
  No inferir generalización externa ni contar filas como arquitecturas independientes.

## Controles de uso

`automatic_deployment_allowed=False` en todas las respuestas. Un resultado favorable sólo puede
sugerir una prueba en sombra con comparación y rollback. Límites excedidos y fallos duros no
pueden ser anulados por el score. El adaptador no cambia pesos, estado, RNG ni archivos del padre.
No cargar los pickles locales desde fuentes externas. No modificar los pesos sellados ni usar
esta reserva para reajustar y luego volver a afirmar validación prospectiva.

Resultados completos y alternativas de continuidad: [informe V1](./RESULTS_V1.md).
