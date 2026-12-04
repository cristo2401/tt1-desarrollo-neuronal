# Evaluador GALAXY.3-R1

## Identidad y uso

Variante ampliada: `artifacts/learning/learned/model.json`, `no_gradient_trees_4`.
Seis regresores ExtraTrees, 64 árboles por cabeza, profundidad máxima 4. El ranking usa
el beneficio B estimado. Las características de gradientes no fueron seleccionadas.
El baseline fijado, `base_rank_linear`, está conservado en `learning/baseline/model.json`.

Uso exclusivo: investigación y consulta sobre candidatos existentes. R1 no genera programas,
no aprende ADN, no cambia estructuras online y no está promovida como reemplazo superior de V1.
La interfaz de consulta utiliza la variante ampliada; no cambia de modelo según el resultado
reservado. Nunca autoriza inserción automática.

## Dominio y datos

Carriers CPU 8×48; receptores 16 PRE_BODY y 32 POST_BODY; tareas procedurales SET/SEQUENCE/GRID.
AdamW fijo, 256 pasos de adquisición y 128 de retorno/reparación. Una pieza por implantación.
2.208 contextos para ajustar modelos, más NOOP explícito; calibración 384; reserva 768.
Son 48 celdas independientes de datos en reserva, condicionales a 24 programas.

Las 1.331 características disponibles incluyen recursos verificados, programa, receptor,
soporte A/B y probes. La variante elegida excluye gradientes. No recibe nombres de tareas,
hashes, semillas, etiquetas de campeón ni paneles finales. Las variables de lesión sólo
alimentan reparación. Los probes no optimizan ni modifican el receptor.

No validado en texto real, visión natural, RL, tamaños arbitrarios de entrada/salida,
combinaciones de varias piezas, otros presupuestos, crecimiento continuo o nuevos optimizadores.

## Salidas y limitaciones medidas

- Delta B, retención A, AUC de retorno, AUC de reparación, natural−permutado y natural−reset.
- Intervalos nominales 90% calibrados por máximos de celda; no hay garantía OOD.
- Memoria: sólo seis celdas de calibración episódica; sin intervalos disponibles.
- Selección con dos pruebas: +0,976 pp B frente a NOOP; +0,381 pp frente a uniforme, con IC95%
  que incluye cero. No pasa el criterio principal.
- Frente a V1, pierde 0,848 pp de adquisición y recupera 3,259 pp de retención relativa.
  Es un compromiso, no superioridad simultánea.
- Primera recomendación: −0,004 pp; Spearman 0,064. No usar sin verificación posterior.
- Retención: 13 de 40 aceptaciones dañan A más de 1 pp. Balanceada y conservadora no aceptan
  ninguna pieza; no existe evidencia de seguridad útil para esos perfiles.
- La mayor parte de la ganancia procede de SET y de una sola pieza. No hay generalidad probada.

## Controles

La interfaz rechaza límites excedidos, receptores incompatibles y fallos de probes.
`automatic_deployment_allowed=False` siempre. Los scores no son probabilidades.
`CONSIDER_SHADOW_TRIAL` sólo permite considerar una evaluación controlada, no insertar.
Preserva pesos, gradientes y RNG. Sólo cargar los modelos locales confiables: utilizan pickle.

Protocolo y pesos están congelados. Una mejora posterior requiere revisión independiente y
nuevos datos reservados. Véase el [informe](./RESULTS_R1.md) para resultados y costes completos.
