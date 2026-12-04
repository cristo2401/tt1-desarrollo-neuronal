# Reporte de entrenamiento Phase 3

Fecha de corte: 2026-08-19. Entorno Mamba: `ml-repro-pytorch`. Dispositivo: RTX 5090.

## Preguntas

1. ¿El organismo completa cinco tareas sin corrupción ni oscilación?
2. ¿El controlador crece sólo cuando la capacidad está realmente presionada?
3. ¿Dormancia y muerte eliminan módulos sin discontinuidad ni estado AdamW huérfano?
4. ¿El regulador fijo reduce interferencia/olvido?
5. ¿Desarrollo o regulación producen una mejora repetible frente a sus controles?

## Diseño

Se ejecutó el factorial `DEV{0,1} x LEARN{0,1}` con cinco semillas por celda en dos suites:

- `SyntheticCapacitySuite`: linear, XOR, spiral, noisy shift y retorno a simple; semillas
  3601–3605.
- `FMNIST_SPLIT_5X2`: pares 0/1, 2/3, 4/5, 6/7 y 8/9; semillas 3401–3405, boundary-blind.

Cada vida usa 500 pasos por tarea, diagnóstico cada 50 y `K_dev=250`; el cooldown estructural es
500. El replay reservoir tiene 500 ejemplos. El test sellado FMNIST se carga sólo después de
completar los 2500 pasos. Los intervalos son IC95% t de Student pareados, `n=5`.

## Resultados primarios

| Suite | Condición | Validación media ± DE | IC95% | Olvido medio | Creció |
|---|---|---:|---:|---:|---:|
| Synthetic | DEV0_LEARN0 | 71.145% ± 0.762 pp | [70.198,72.091]% | 7.207% | 0/5 |
| Synthetic | DEV0_LEARN1 | 71.059% ± 0.659 pp | [70.241,71.876]% | 6.496% | 0/5 |
| Synthetic | DEV1_LEARN0 | 71.344% ± 0.552 pp | [70.658,72.029]% | 9.266% | 4/5 |
| Synthetic | DEV1_LEARN1 | 71.781% ± 1.269 pp | [70.205,73.357]% | 6.160% | 4/5 |
| FMNIST | DEV0_LEARN0 | 19.967% ± 0.011 pp | [19.953,19.980]% | 79.180% | 0/5 |
| FMNIST | DEV0_LEARN1 | 78.936% ± 0.845 pp | [77.886,79.985]% | 18.322% | 0/5 |
| FMNIST | DEV1_LEARN0 | 19.967% ± 0.011 pp | [19.953,19.980]% | 79.180% | 0/5 |
| FMNIST | DEV1_LEARN1 | 78.936% ± 0.845 pp | [77.886,79.985]% | 18.322% | 0/5 |

El test sellado FMNIST fue 19.950% sin regulador y 77.724% con regulador.

## Efectos factoriales pareados

| Suite/métrica | Desarrollo | Regulación | Interacción |
|---|---:|---:|---:|
| Synthetic accuracy | +0.461 pp `[-0.373,+1.295]` | +0.176 pp `[-0.388,+0.739]` | +0.523 pp `[-0.732,+1.779]` |
| Synthetic olvido | +0.861 pp `[-0.872,+2.595]` | -1.908 pp `[-3.639,-0.177]` | -2.395 pp `[-5.233,+0.444]` |
| FMNIST accuracy | 0.000 pp | +58.969 pp `[+57.923,+60.014]` | 0.000 pp |
| FMNIST olvido | 0.000 pp | -60.858 pp `[-62.077,-59.639]` | 0.000 pp |

No se acepta la hipótesis de superioridad del desarrollo: el IC95% de accuracy incluye cero. Sí se
acepta, para este protocolo, que el regulador/replay reduce olvido FMNIST; el efecto es grande,
pareado y direccionalmente favorable en 10/10 comparaciones.

## Qué creció y cuánto tardó

En Synthetic, ocho de diez vidas con `DEV1` crecieron. Hubo 16 WIDEN y seis ADD_BLOCK. El primer
crecimiento ocurrió, en promedio, en el paso 675. Las vidas `DEV1_LEARN0` terminaron con 97.2
parámetros de media y `DEV1_LEARN1` con 63.6, frente a 22 estáticos.

El estrés reproducible parte de ancho 2 y LR lenta. Las acciones fueron:

| Paso | Tarea | Acción | Anatomía/parámetros |
|---:|---|---|---|
| 1400 | XOR | WIDEN | ancho 2→3; 12→17 |
| 2550 | SPIRAL | WIDEN | ancho 3→4; 17→22 |
| 3800 | NOISY_SHIFT | ADD_BLOCK | 22→62 |

Las tres transacciones hicieron commit, no hubo rollback, la oscilación fue 0 y el checkpoint final
restauró ancho 4, un bloque y las cuatro identidades `MATURE`.

En FMNIST no hubo crecimiento. Aunque plateau e interferencia eran altos en cambios de tarea, sólo
18–35% de las unidades participaban en varios diagnósticos. Añadir capacidad habría confundido
olvido con saturación; el regulador elevó replay cerca de su máximo y fue la respuesta correcta.

## Dormancia y poda

La secuencia natural no podó módulos útiles. Para validar el mecanismo sin forzar una conclusión se
ejecutó un control nulo entrenado: después de entrenar la base se insertó un bloque residual de
salida cero y se protegió de aprendizaje. El XAI midió contribución nula.

- Paso 900: `MATURE→DORMANT`, delta máximo de logits `0.0`.
- Pasos 900–1400: 500 pasos de observación dormante.
- Paso 1400: `DORMANT→DEAD`, compactación Phase 2, delta `0.0`.
- Parámetros: 626→82.
- Cobertura AdamW: exactamente igual al conjunto de parámetros activos.

Este control demuestra seguridad de eliminación, no beneficio de una poda útil. Una poda dañina
sigue siendo rechazada por shadow validation; si una compactación falla, Phase 3 reactiva el módulo
y extiende cooldown.

## Recursos y estabilidad

- 40/40 vidas completas; 100,000 optimizer steps agregados.
- 200 checkpoints primarios de tarea.
- 0 NaN/Inf, 0 violaciones de cap, 0 acciones separadas por menos de `K_dev`.
- Oscilación máxima 0.0; 0 rollbacks inesperados.
- Peak VRAM primario máximo 0.0741 GiB; estrés 0.0655 GiB.
- Contrato: soft 8 GiB, holgura 16, stress 22, emergencia 24, reserva libre mínima 8.

La RTX 5090 no fue el factor limitante. El hard cap Phase 3 y el filtro homeostático dominaron; esto
es deseable antes de escalar a anatomías heterogéneas de Phase 5.

## Mejoras surgidas del piloto

1. Dormancia pasó de administrativa a un gate persistente real en el `forward`.
2. Phase 2 ganó compactación exacta de bloques dormantes y limpieza de AdamW.
3. `K_dev` pasó de rejilla global a separación mínima para no perder evidencia por alineamiento.
4. Saturación distingue rango efectivo y unidades realmente participantes.
5. Uso de bloques mide contribución relativa, no sólo valores distintos de cero.
6. Budget pressure actúa cerca de la mitad del cap, no penaliza redes pequeñas desde el nacimiento.
7. Test sellado se carga exclusivamente después del entrenamiento.
8. Checkpoint reconstruye anatomía dinámica completa y RNG.
9. VRAM tiene preflight con reserva explícita.

## Limitaciones

- Cinco semillas bastan para G2, no para una afirmación universal.
- El MLP FMNIST tiene capacidad ociosa; se necesita una suite visual más exigente para evaluar
  desarrollo estructural bajo imagen real.
- La poda útil no apareció naturalmente. Sólo se demostró poda segura de un control nulo.
- El controlador sigue siendo heurístico y específico de Phase 3; no hereda genotipo.
- El peak de VRAM es demasiado pequeño para validar empíricamente los tiers altos. El preflight y la
  reserva están verificados, pero el estrés 16–22 GiB debe esperar arquitecturas mayores.

Datos completos: [aggregate.json](../artifacts/p3_pilot_20260819/aggregate.json) y
[runs.csv](../artifacts/p3_pilot_20260819/runs.csv).
