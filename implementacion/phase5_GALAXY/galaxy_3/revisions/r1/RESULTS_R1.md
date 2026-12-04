# GALAXY.3-R1 — resultados y diagnóstico

15 de octubre de 2026. Campaña completada. **La revisión no supera el criterio principal y no
reemplaza a V1 como solución superior. No se abre GALAXY.4.**

R1 mejora el diseño experimental y encuentra un compromiso distinto entre adquisición y daño,
pero no resuelve la selección fiable de piezas. La representación ampliada pierde adquisición
frente a V1 en este nuevo test, aunque conserva mejor A. Los perfiles protectores no actúan.
No hay fallos numéricos que expliquen estos resultados.

## 1 Qué se implementó y probó

- Ranking lineal/MLP por pares dentro del mismo contexto, con NOOP explícito.
- Orden/atributos de las primitivas, correlaciones por posición y retardos, probes de gradientes
  y de interferencia A/B sin optimizar ni alterar el receptor.
- Baselines y modelos elegidos por utilidad de selección en desarrollo, no por MAE.
- Separación entre adquisición, perfil balanceado y perfil conservador con incertidumbre.
- Nuevos programas y semillas, controles estáticos, congelación y una interfaz de sólo consulta.
- Los fallos posteriores de retorno/reparación, si ocurrieran, no borrarían una adquisición válida
  ni influirían retroactivamente en su selección. Esta independencia tiene una prueba técnica.

Se evaluaron 17 configuraciones/reglas en tres folds. La mejor variante ampliada fue
`no_gradient_trees_4`: seis regresores ExtraTrees, 64 árboles por cabeza, profundidad máxima 4.
Ni los gradientes ni las MLP justificaron su elección. El baseline principal fue
`base_rank_linear`, aprendido con características básicas y seleccionado por utilidad.

En desarrollo, el baseline alcanzó +1,090 pp B; la variante ampliada, +0,809 pp; uniforme,
+0,480 pp. Esos números no son resultados reservados. Se fijaron ambos modelos y λ=0,5 antes
del test. No se eligió retrospectivamente la mejor política de la reserva como nuevo ganador.

Fuentes: [protocolo congelado](./PROTOCOL.md),
[selección y calibración](./artifacts/learning/summary.json).

## 2 Qué población representa la prueba

| Cohorte | Programas nuevos | Contextos candidato–tarea–semilla–receptor |
|---|---:|---:|
| Desarrollo | 72 | 1.152 |
| Calibración | 24 | 384 |
| Reserva | 24 | 768 |
| Total nuevo | 120 | 2.304 |

Además se reutilizaron 1.056 contextos V1 sólo para ajuste: 2.208 contextos de entrenamiento,
más filas NOOP explícitas. La reserva antigua dejó de ser test nuevo.

Las firmas estructurales son nuevas respecto de la fábrica fuente y disjuntas entre cohortes.
Eso no certifica equivalencia matemática ni independencia semántica completa. Se mantiene la
misma gramática y las doce tareas procedurales de SET, SEQUENCE y GRID: **no son nuevas tareas
de texto, imágenes naturales o RL**. Son programas aleatorios tipados, no una nueva muestra de
campeones de búsqueda. Esta población difiere de V1; las comparaciones válidas entre versiones
que aparecen abajo se hicieron sobre los mismos contextos nuevos.

Los 288 padres calificaron y sus 288 lesiones fueron informativas. La reserva contiene
96 decisiones, pero sólo **48 celdas mecanismo–semilla**. Los receptores se promedian dentro
de cada celda. Los intervalos usan 20.000 remuestreos jerárquicos y son condicionales al catálogo
fijo de 24 programas; no representan generalización a toda arquitectura posible.

## 3 Resultado reservado principal

Todos los deltas de esta tabla son respecto de continuar con NOOP, **que sí sigue entrenando
en B**, sólo sin añadir la pieza. pp significa puntos porcentuales.

| Política fijada antes del test | ΔB | ΔA tras B | Piezas aceptadas / 96 |
|---|---:|---:|---:|
| R1 ampliada | +0,976 pp | −1,554 pp | 40 |
| Baseline lineal R1 | +0,308 pp | −0,632 pp | 42 |
| Uniforme | +0,594 pp | −2,481 pp | 54 |
| V1 congelada | +1,824 pp | −4,814 pp | 67 |
| Tamaño descendente | +1,843 pp | −5,423 pp | 71 |
| Balanceada R1 | 0 | 0 | 0 |
| Conservadora R1 | 0 | 0 | 0 |

La variante ampliada frente al baseline obtiene **+0,667 pp**, IC95% **[−0,021; +1,945]**.
No alcanza el margen prefijado de +1 pp ni excluye cero. Frente a uniforme obtiene
**+0,381 pp**, IC95% **[−0,345; +1,449]**. Por tanto, `robust_selection_passed=false`.

Frente a V1, R1 cambia el compromiso:

- Adquisición: **−0,848 pp**, IC95% [−1,989; −0,093].
- Retención adicional: **+3,259 pp**, IC95% [+1,533; +5,317].

Hay evidencia interna de menos daño relativo, no de superioridad simultánea. Entre las
aceptaciones, 13/40 de R1 perjudican A más de 1 pp, frente a 48/67 de V1. Las tasas descriptivas
son 32,5% y 71,6%, con intervalos agrupados amplios: [3,6%;59,2%] y [50,7%;88,2%]. Sus conjuntos
de aceptaciones son diferentes; no deben tratarse como una comparación causal pareada por pieza.

La primera recomendación de R1, sin consultar las dos adaptaciones internas, obtiene
**−0,004 pp** frente a NOOP: prácticamente cero. Spearman medio dentro de los pools es **0,064**.
El beneficio con verificación no demuestra que el ranking autónomo sea bueno.

Fuentes: [evaluación principal](./artifacts/reserved/analysis.json),
[diagnóstico agrupado](./artifacts/diagnostics/review.json).

## 4 Por qué la protección se bloquea

El análisis posterior no cambia políticas ni criterios. Distingue tres obstáculos:

1. **La ordenación balanceada concentra las pruebas en piezas casi inertes.** Sus 192 candidatos
   revelados pasan el límite interno de retención, pero ninguno supera +0,5 pp B. No es un error
   de comparación del umbral: no hubo ninguna pieza elegible entre sus dos propuestas por pool.
2. **Existen oportunidades, pero son escasas y difíciles de verificar.** Entre los 768 candidatos,
   22 cumplen las condiciones en el panel exterior, distribuidos en 21 decisiones. En el panel
   interno las cumplen 19; sólo cuatro coinciden en ambos paneles. Ninguna de las 22 oportunidades
   exteriores estaba entre las 192 propuestas balanceadas.
3. **El pool también limita lo alcanzable.** Un oráculo que mira todos los resultados finales
   alcanzaría +2,372 pp B sin protección, pero sólo +0,344 pp manteniendo daño adicional A≤1 pp.
   Es un techo descriptivo del catálogo observado, sesgado favorablemente por mirar el test;
   no es un algoritmo ejecutable ni un nuevo resultado confirmatorio.

Incluso el diagnóstico que examina las ocho adaptaciones internas y elige con ese filtro obtiene
−0,010 pp B exterior. Usa más presupuesto y no compite en el criterio principal. Advierte que
ampliar el top-k por sí solo no arreglaría necesariamente la baja concordancia entre paneles.

La abstención total no demuestra conservación aprendida. Sin implantar nada, NOOP pasa de
94,12% en A antes de B a 70,03% después de entrenar B. R1 queda en 68,47%; V1, en 65,22%.
**Evitar daño estructural adicional no equivale a resolver el olvido provocado por entrenar B.**

Fuente: [análisis de fallos](./artifacts/diagnostics/failure_analysis.json).

## 5 Generalidad, memoria y controles

El beneficio R1 se concentra en SET: +2,905 pp B, frente a +0,012 pp en GRID y +0,009 pp en
SEQUENCE. Una sola pieza SET aporta casi toda la ganancia neta y también una parte importante
del daño. Sus genes son `LINEAR(32), ADD_STATE, ADD_SKIP(1), PAIR_DOT(4)`; esto no certifica que
esté utilizando memoria episódica útil. Las 40 aceptaciones R1 incluyen lectura de estado, pero
la sintaxis de estado y su utilidad causal son preguntas diferentes.

En las 24 decisiones episódicas, la política R1 obtiene natural−permutado **+0,068 pp** y
natural−reset **+0,041 pp**, descriptivos y pequeños. No hay prueba de memoria general fiable.
La calibración tiene 24 celdas para adquisición/retención/retorno/reparación, pero sólo seis
episódicas, por debajo del mínimo de ocho: **las dos cabezas de memoria no tienen intervalos
calibrados**. Aumentar familias no sustituyó suficientes réplicas episódicas independientes.

En los 768 candidatos, el MAE B es 0,705 pp. La cobertura marginal es 98,18% con radio 5,381 pp;
retención cubre 100% con radio 18,206 pp. Son intervalos amplios, no una certificación de
decisiones útiles. La cobertura de reparación es 93,36%; su radio, 0,939 pp. La cobertura por
fila no debe confundirse con una garantía simultánea ni OOD.

La media de todas las piezas aleatorias supera NOOP por +0,278 pp, pero queda **−0,903 pp**
bajo los controles estáticos de parámetros/MAC. En esta matriz ambos controles coinciden;
no son dos evidencias independientes. Esta media no invalida los campeones previos de GALAXY.2,
que pertenecen a otra población seleccionada, ni prueba superioridad de las primitivas.

## 6 Ejecución, reproducibilidad y costes

- **125 tests aprobados**, sin skips finales: G2, su revisión focalizada, G3 V1, R1, reanudación,
  neutralidad, selección sin test, preservación de gradientes/RNG e interfaces.
- Mamba existente; hasta doce trabajadores CPU para twins. Se conserva el benchmark previo
  CPU/CUDA de carriers pequeños. No se instalaron entornos ni se cerraron servicios.
- 2.304 contextos completos nuevos, sin fallos numéricos de adquisición, probes o diagnósticos.
- 15.024 trayectorias únicas completas de twins: 2.588.672 actualizaciones. Aproximadamente
  3.640,9 s sumados entre trabajadores; **no es tiempo de pared**.
- Validación de modelos: 255,5 s; ajustes finales: 8,85 s para la variante ampliada y 3,13 s
  para el baseline. Desde el primer freeze hasta completar la reserva: unos 11 min 49 s;
  desarrollo/calibración, 4 min 40 s; reserva, 2 min 16 s. No incluye implementar ni documentar.
- Los 768 probes reservados suman 11,96 s. Las dos adaptaciones reveladas por R1 suman
  81,82 s de adquisición entre trabajadores, frente a 85,51 s en uniforme. Se añaden inferencia,
  NOOP, preentrenamiento y costes compartidos. **No se afirma eficiencia end-to-end ni igualdad
  de cómputo total**. La auditoría completa entrena muchos más candidatos que una política.
- Checkpoints cada 16 pasos y cada época del ranker. Campaña completada, sin autoarranque.
  Código, entradas de aprendizaje, predicciones y modelos tienen hashes verificados.
  La implementación y la entrega V1 permanecen intactas.
- Aproximadamente 2,3 GiB de artefactos locales, incluidos modelos y checkpoints.

## 7 Conclusión y siguiente decisión

**R1 es una mejora de instrumentación y evidencia, no un reemplazo globalmente mejor de V1.**
No confirma, dentro del presupuesto ensayado, la hipótesis práctica de que bastaba añadir más
descriptores/gradientes y una MLP para resolver el ranking. No descarta otras representaciones
ni la utilidad de las primitivas.

El siguiente experimento debería seguir en GALAXY.3 y separar tres objetivos, con nuevos datos
reservados y presupuesto fijado antes de entrenar:

1. Construir vecindarios de programas relacionados con contrastes funcionales verificables,
   incluyendo piezas útiles/dañinas/inertes. No basta con nuevos hashes de programas aleatorios.
2. Medir repetibilidad y margen de detección de beneficios pequeños entre paneles e
   inicializaciones. Aprender mejora/riesgo con incertidumbre, no premiar la inercia como éxito.
3. Contrastar representaciones relacionales programa–receptor con baselines fuertes y localizar
   qué interacciones ayudan. La arquitectura más compleja sólo se conserva si lo demuestra.

La conservación absoluta requiere además mecanismos de entrenamiento/aislamiento/memoria del
fenotipo; no puede exigirse que un selector, por sí solo, elimine todo el olvido de NOOP.
Eso no autoriza a saltarse el problema de ranking antes de conectar un ADN autónomo.

Estos siguientes experimentos **no se han iniciado**. No se reutilizará esta reserva para
reajustar y volver a presentarla como evaluación ciega.
