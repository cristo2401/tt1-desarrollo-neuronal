# Phase 5-SOL — amenazas a la validez

Estado: `TECHNICAL_DISCOVERY_V12_EXECUTED`; no constituye un freeze confirmatorio.

## 1. Held-outs contaminados

Los held-outs composition/depth de ambas arenas se consultaron durante V1–V12. Informaron cambios
de arquitectura, objetivos, coordenadas, causalidad y corrección V12.

Mitigación: tratarlos como development y crear una Arena nueva después de congelar candidato y
análisis. Riesgo residual: la nueva Arena seguirá reflejando conocimiento conceptual aprendido aquí.

## 2. Tests históricos abiertos

Los tests de las seis familias reales se abrieron en fases anteriores. Un re-split no recupera
independencia.

Mitigación: sólo réplica ecológica. La generalización requiere suite externa definida antes de
descarga y test `SEALED_NOT_ACCESSED` hasta un preregistro separado.

## 3. Selección adaptativa V1–V12

Cada revisión nació de resultados previos. V8–V11 no son réplicas y escoger V12 maximiza sobre el
mismo entorno de desarrollo.

Mitigación: ledger completo, no agregar versiones y usar sólo las seis seeds V12 como bloque
canónico. Riesgo residual: estiman desempeño de development, no error confirmatorio.

## 4. Seis seeds siguen siendo pocas

V8–V11 usaron una seed principal; V12 y R2 usan seis seeds pareadas. El bootstrap descriptivo puede
ser inestable para efectos modestos y múltiples endpoints.

Mitigación: publicar deltas por seed, fracción de signos e IC, sin tests de significancia. Reservar
seeds nuevos para confirmación.

## 5. Arena alineada con el mecanismo

Las tareas sintéticas fueron construidas con primitivas que SOL puede representar. Una ventaja puede
ser tautológica o no transferir.

Mitigación: composiciones completas, distractores, profundidad y geometrías distintas; suite externa
untouched en el futuro. Riesgo residual: Arena mide competencia diseñada, no naturalidad universal.

## 6. Shortcuts y task-ID implícito

Media, norma, shape o source pueden revelar label/familia. GRID, SEQUENCE y SET son distinguibles
aunque no se entregue un ID opaco.

Mitigación: labels y pares contrabalanceados, múltiples templates por interfaz, sin interface-key en
recycler/gate. Riesgo residual: la geometría necesaria identifica modalidad.

## 7. `SOL_T1` no es equal-MAC

T1 omite la segunda iteración y su backward. `T1ShamRecycler` puede añadir un segundo forward sin
gradiente, pero tampoco iguala el entrenamiento completo.

Mitigación: usar el contraste sólo como diagnóstico o construir un control con forward/backward
pareados. Hasta entonces no sustenta una atribución causal de T2.

## 8. Sham de patrón no iguala backward

`SOL_NO_PATTERN_SHAM` ejecuta C bajo `no_grad`, descarta salida y entrega tokens cero. Iguala parte del
forward, no gradientes ni parámetros-paso.

Mitigación: etiquetarlo como sham forward. La señal positiva C es evidencia interna convergente, no
confirmación causal resource-matched.

## 9. Matching R2 es retrospectivo y no conjunto

El grid v1 falló. R2 se congeló después de observar V12 y añadió width 120 sin mirar performance.
PARAM cumple 0,145% de parámetros pero usa 92% menos MACs; COMPUTE cumple 2,171% de MACs pero usa
12,42× parámetros. Ninguno iguala ambas variables.

Mitigación: conservar v1/R2 inmutables, reportar los dos estimandos por separado y etiquetar la
campaña `RETROSPECTIVE_CONTAMINATED_DESCRIPTIVE_ONLY`.

## 10. Narrativa selectiva frente a estáticos

SOL gana endpoint de composición, pierde endpoint de profundidad, y pierde train AUC frente al
compute-match. Elegir sólo la métrica favorable produciría una conclusión falsa de superioridad.

Mitigación: reportar train/composition/depth, endpoint/AUC e IC completos. Conclusión permitida:
señal específica, no superioridad global.

## 11. T2 confundido con profundidad y gates

La continuación adaptativa escala una segunda iteración. Su efecto puede confundirse con profundidad,
el `GATED_ADD` algebraico, fusion gate o prior inicial de continuación.

Mitigación: medir probabilidad/sensores/gradientes y comparar gates fijo/aleatorio/adaptativo bajo
recursos válidos. Riesgo residual: gates en serie son parcialmente no identificables.

## 12. T2 no ahorra cómputo

El candidato de la segunda iteración se calcula antes de aplicar el gate. Probabilidad baja no
significa menor coste.

Mitigación: describir V9–V12 como mezcla acotada, no early exit. Saltar cómputo requeriría otra
política y otro protocolo.

## 13. Corrección V12 y doble supervisión

V12 aísla A usando values P/C detached, base P+C limpia, head bias-free, auxiliar 0.25 y L2 0.01.
Aun así, main loss y auxiliar entrenan la corrección, y heads/gates por interfaz pueden explicar parte
del efecto sin una primitive heredable.

Mitigación: ablations factoriales de auxiliar, L2, head y gate; registrar qué cruza cuerpos.

## 14. Techo en retención/recovery

Los endpoints train ya eran 1.0 antes de interferencia. Retención 1.0 sin espacio para caer y recovery
1.0 con gap cero no prueban memoria.

Mitigación: tareas/interferencia más difíciles y recovery sólo cuando exista gap, bajo templates
nuevos.

## 15. Generalización desigual

Binding es más fácil que grid/temporal y SOL pierde consistentemente endpoint de profundidad frente a
ambos estáticos.

Mitigación: resultados por familia/split; ningún macro permite compensar daño. La profundidad pasa a
ser una hipótesis de fallo, no un éxito ocultable.

## 16. Memoria EMA inactiva

K existe, pero todas las campañas registran cero writes y ocupación. No puede explicar retención ni
recibir crédito.

Mitigación: protocolo separado write-enabled con elegibilidad, reads/reemplazos y control no-memory.
Hasta entonces `MECHANISM_NOT_TESTED`.

## 17. `FixedSlotBank` aislado

Banco y transacciones están implementados/testeados, pero no conectados al organismo. Rollback
unitario no demuestra crecimiento o poda útil.

Mitigación: excluirlo de veredictos. Integración futura necesita anchors, optimizador/RNG
transaccional, daño, shams de eventos y freeze propio.

## 18. Dos significados de reciclaje

V9–V12 refinan representaciones; `RECYCLE_SLOT` reasigna estructura. Mezclarlos atribuiría resultados
a un mecanismo ausente.

Mitigación: `REFINE/CONTINUE` para A y `RECYCLE_SLOT` sólo para transacciones estructurales.

## 19. Herencia confundida con fenotipo

Transferir adapters, heads, gates específicos, optimizador o replay podría resolver tareas sin genoma
reutilizable.

Mitigación: registro explícito; P, heads, optimizador, replay y estado transitorio frescos. La utilidad
causal de herencia SOL no fue probada.

## 20. Programa algebraico no identificado

Tener `PROJECT/GATED_ADD` en el blueprint no demuestra que la DSL cause el resultado. Cambios de
programa alteran profundidad y paths.

Mitigación: programas shuffled/ablated con firmas, profundidad y recursos pareados sobre templates
nuevos.

## 21. Sondas post hoc

Ablaciones C/T1/correction sobre checkpoints Full son diagnósticos congelados, pero elegidos durante
desarrollo. Un logit flip no equivale a efecto causal de entrenamiento.

Mitigación: usar convergencia con condiciones entrenadas sólo como hipótesis; preregistrar cualquier
sonda primaria futura.

## 22. Determinismo no implica eficacia

Checkpoints byte-exactos, hashes válidos, cero writes y manifests iguales descartan errores de
ejecución, no prueban el mecanismo.

Mitigación: separar integridad, endpoint funcional y contraste causal en todo reporte.

## 23. Contadores de recursos

MACs analíticos pueden omitir operaciones funcionales. R2 corrigió explícitamente attention y
`F.linear`, pero activaciones, normalización, masking y movimiento siguen fuera; wall time depende del
hardware.

Mitigación: declarar convención y breakdown, contar MACs diferenciables y complementar con tiempo y
memoria. No equiparar MAC con latencia universal.

## 24. Multiplicidad

Dos arenas, familias, splits, endpoints, revisiones y sondas permiten cherry-picking. Los IC actuales
son descriptivos y no llevan ajuste confirmatorio.

Mitigación: ledger completo y tablas exhaustivas. Holm/no-inferioridad sólo después de congelar un
plan futuro; no retroaplicarlos.

## 25. Suite externa indefinida

Elegirla después de V8–V12/R2 permitiría seleccionar un dominio favorable.

Mitigación: congelar nombre, proveedor, licencia, tareas, splits, métricas, presupuesto y análisis
antes de descarga. Mientras el template siga `NOT_PREREGISTERED` y el test
`SEALED_NOT_ACCESSED`, ningún mecanismo puede recibir `VALIDATED` ni `SOL_GO`.
