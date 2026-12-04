# Phase 3.5 — análisis previo a abrir el test

Semillas: `[3801, 3802, 3803, 3804, 3805]`. El test oficial continúa sellado.

| Condición | Validation | AUC | Parámetros finales | GPU s |
|---|---:|---:|---:|---:|
| ADAPTIVE | 0.5015 | 0.4730 | 1578506 | 14.8 |
| STATIC_SMALL | 0.4301 | 0.4254 | 49338 | 14.5 |
| STATIC_FINAL | 0.5274 | 0.5164 | 1578506 | 14.9 |
| STATIC_COMPUTE | 0.4967 | 0.5011 | 822554 | 14.6 |
| YOKED_COMPUTE | 0.4880 | 0.4843 | 1578506 | 14.7 |

Estado técnico: `True`.
Estado científico: `QUALIFIED_ENDPOINT_TIMING_GAIN_WITH_AUC_TRADEOFF`.

## Contrastes pareados

| Control | Delta endpoint | IC95% | Delta AUC | IC95% |
|---|---:|---:|---:|---:|
| STATIC_SMALL | +0.0714 | [+0.0636,+0.0792] | +0.0475 | [+0.0373,+0.0577] |
| STATIC_FINAL | -0.0260 | [-0.0308,-0.0211] | -0.0434 | [-0.0539,-0.0330] |
| STATIC_COMPUTE | +0.0048 | [-0.0099,+0.0194] | -0.0281 | [-0.0351,-0.0211] |
| YOKED_COMPUTE | +0.0134 | [+0.0092,+0.0176] | -0.0113 | [-0.0162,-0.0064] |

Las diferencias son ADAPTIVE menos control. El beneficio final frente a YOKED_COMPUTE coexiste con una AUC inferior: hay evidencia de valor del timing en el endpoint, no superioridad global. Frente a STATIC_COMPUTE el IC95% cruza cero.
