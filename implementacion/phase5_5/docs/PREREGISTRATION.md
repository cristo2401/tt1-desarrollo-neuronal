# Phase 5.5 — preregistro de control conjunto y memoria en tres pasadas

Estado inicial: `PREREGISTERED_NOT_RUN`.

Phase 5 permanece inmutable. Phase 5.5 pregunta si una política entrenada puede elegir módulos
heterogéneos y modificar un vector heredable que afecte decisiones futuras, y si ambos mecanismos
aportan algo que no expliquen una heurística miope, azar o capacidad estática.

## Separación de información

- `T_EVO_P5`: ensayos de módulos y entrenamiento PPO.
- `T_META_P5`: estimación congelada de utilidad y datos de adquisición/fine-tuning.
- `T_TEST_P5`: evaluación interna final; no genera gradientes ni selecciona controladores.
- Los tests oficiales de datasets reales permanecen sellados.
- El controlador recibe descriptores del lote, utilidades estimadas, anatomía, presión de recursos,
  historia de recompensa y genoma. No recibe necesidad, variante, familia ni task-ID.

## Gramática y decisiones

Siete expertos: MLP, convolución local, convolución dilatada residual, GRU, atención, residual MLP y
residual gated-MLP. La acción fenotípica elige el experto. La acción genotípica mantiene o incrementa
/decrementa uno de siete sesgos heredables. Esos genes se suman explícitamente a los logits de la
política fenotípica siguiente, por lo que no son metadatos decorativos.

## Tres pasadas

1. Adquisición: doce tareas secuenciales, crecimiento seguro, replay pequeño y controlador fijo.
2. Inferencia: pesos, anatomía, controlador y genoma congelados; se reevalúan todas las experiencias.
3. Recuperación: fine-tuning en variantes nuevas y comparación pareada entre organismo heredado,
   el mismo organismo con genoma cero, anatomía igualada reinicializada y MLP frío.

La prueba primaria usa 12 semillas contrabalanceadas entre historias local, temporal y relacional.
La unidad inferencial es la vida completa, no cada minibatch. Se reportan efectos pareados, intervalos
bootstrap, parámetros totales/activos y tiempo. Un resultado negativo conserva valor: impedirá atribuir
al genoma una mejora producida solo por el fenotipo o la gramática ampliada.

