# Phase 5-SOL — informe de discovery V12

Estado: `RETROSPECTIVE_CONTAMINATED_DESCRIPTIVE_ONLY`.

Fecha de cierre técnico: 2026-08-21. Este informe resume la campaña V12 y su extensión de controles
estáticos R2. No es un preregistro, no contiene un test virgen y no autoriza lenguaje confirmatorio.

## Resumen ejecutivo

V12 consiguió un avance real pero acotado: la rama de patrones C dejó de ser sólo una ruta que mueve
logits y mostró contribución funcional reproducida en composición algebraica y en held-outs modales
de grid/temporal. Esa es la señal más fuerte de Phase 5-SOL hasta ahora.

El resto obliga a contener la conclusión:

- T2 adaptativo no superó consistentemente T1;
- el deployed correction de A fue perjudicial en la sonda grid-composition;
- la generalización algebraica a profundidad falló frente a ambos estáticos;
- retención/recovery de train estuvieron saturados y no informan memoria;
- K tuvo cero escrituras y el banco transaccional nunca se conectó;
- el sham C no iguala backward y T1 no es equal-MAC;
- todos los held-outs fueron observados durante V1–V12.

Conclusión: **señal composicional de C, no superioridad global de SOL ni validación de A, K,
herencia o plasticidad estructural**.

## 1. Preguntas evaluadas

1. ¿La rama C aporta algo más que parámetros/ruido?
2. ¿La segunda iteración adaptativa T2 aporta sobre T1?
3. ¿SOL mejora adaptación, retención o recovery en el schedule modal A→B→C→A?
4. ¿SOL supera redes estáticas pareadas por parámetros o por cómputo?
5. ¿Las garantías de inferencia congelada y reproducibilidad se sostienen?

## 2. Diseño

### 2.1 Candidato

`CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12`:

- P/C producen 8×48 tokens por rama;
- coordenadas explícitas y máscara temporal sin futuras keys;
- values P/C detached dentro del banco observado por A;
- base de logits P+C sin A ni memoria;
- primera iteración siempre activa y segunda continuación adaptativa acotada;
- correction head residual, bias-free e inicialmente neutra;
- objetivo auxiliar recycler 0.25 sobre base detached;
- penalización L2 0.01 sobre la corrección desplegada;
- memoria EMA K=8 integrada con writes desactivados.

### 2.2 Seeds y presupuesto

- seeds pareadas: 50901–50906;
- algebra: 240 updates, batch 64;
- modal: 80 updates por etapa, batch 64;
- análisis: bootstrap percentil determinista de la media pareada, 10.000 remuestreos;
- intervalos: descriptivos, sin test de significación ni corrección confirmatoria de multiplicidad.

### 2.3 Condiciones SOL

- `SOL_FULL_T2`;
- `SOL_T1`;
- `SOL_NO_PATTERN_SHAM`.

T1 no está igualado en MACs de entrenamiento. El sham C ejecuta forward bajo `no_grad`, descarta la
salida y anula tokens; no iguala backward.

## 3. Resultado de C: Full frente a no-pattern

### 3.1 Algebra

| Métrica | Delta Full−NoPattern | IC95% descriptivo | Signos |
|---|---:|---:|---:|
| composition AUC | +0.014431 | [0.005968, 0.024631] | 6/6 positivos |
| composition endpoint | +0.026042 | [0.003472, 0.052951] | 5/6 positivos, 1 negativo |
| depth AUC | −0.001953 | [−0.008626, 0.008138] | 1/6 positivos |
| depth endpoint | +0.001302 | [−0.019531, 0.020833] | mixto |

La señal se concentra en composición; no se reproduce en profundidad algebraica.

### 3.2 Modal

| Etapa/split | Delta AUC Full−NoPattern | IC95% descriptivo |
|---|---:|---:|
| A inicial / composition | +0.073134 | [0.052951, 0.098535] |
| A inicial / depth | +0.102214 | [0.089844, 0.116211] |
| A retorno / composition | +0.022135 | [0.013021, 0.030382] |
| A retorno / depth | +0.030273 | [0.007487, 0.052409] |

Sondas congeladas dentro del checkpoint Full:

| Sonda | Delta medio al conservar C | IC95% descriptivo |
|---|---:|---:|
| grid / held composition | +0.032986 | [0.027778, 0.038194] |
| temporal / held depth | +0.062500 | [0.036458, 0.093750] |

Estas dos fuentes son coherentes con uso funcional de C. No son independientes: comparten seeds,
arena y decisiones de desarrollo.

## 4. Resultado de A/T2: Full frente a T1

| Métrica algebra | Delta Full−T1 | IC95% descriptivo |
|---|---:|---:|
| composition AUC | −0.000868 | [−0.001736, −0.000217] |
| composition endpoint | −0.003472 | [−0.006944, −0.000868] |
| depth AUC | +0.000163 | [−0.002604, 0.002604] |
| train AUC | −0.000130 | [−0.000781, 0.000521] |

Los resultados modales fueron cercanos a cero o mixtos. En la sonda Full, aplicar la corrección
unitaria de A en grid held-composition cambió accuracy en −0.045139,
IC [−0.048611, −0.041667].

Resultado: el mecanismo ejecuta y es auditable, pero no hay evidencia de ventaja de la segunda
iteración. El próximo protocolo debe decidir si eliminar T2, reformular su objetivo o construir un
comparador de cómputo realmente válido.

## 5. Retención y recovery

Los endpoints A/B sobre `train_discovery` alcanzaron 1.0 antes y después de interferencia. Recovery
también fue 1.0, pero el gap previo era cero; por eso la fracción recuperada es nula/no definida, no
“memoria perfecta”.

No se emite afirmación sobre continual learning robusto. Una prueba informativa necesita interferencia
que produzca margen de olvido y evaluación en composiciones no usadas para ajustar la arquitectura.

## 6. Enmienda R2 y controles estáticos

### 6.1 Por qué fue necesaria

El grid v1 no contenía una red dentro de 1% de parámetros para el target V12. Tras observar V12 se
creó `resource_grid_v12_r2.json`: enmienda retrospectiva, descriptiva y ciega a performance. Añadió
únicamente width 120 y se congeló antes del runner estático.

El freeze conserva `runner_contract.status=NOT_EXECUTED`. Esto es correcto: registra la intención en
el momento del freeze. Los runs posteriores se almacenan aparte y no reescriben el contrato.

### 6.2 Perfiles

| Condición | Depth/width | Parámetros | Mismatch params | MACs train B64 | Mismatch MACs |
|---|---:|---:|---:|---:|---:|
| SOL V12 | — | 73.789 | target | 179.466.624 | target |
| PARAM | 4/120 | 73.682 | 0,145% | 14.054.400 | 92,17% menos |
| COMPUTE | 4/512 | 916.482 | ≈12,42× los params de SOL | 175.570.944 | 2,171% |

COMPUTE **no** está pareado por parámetros. Del mismo modo, PARAM no está pareado por cómputo.

### 6.3 Medias de las seis seeds

| Condición | Endpoint train | Endpoint comp | Endpoint depth | AUC train | AUC comp | AUC depth |
|---|---:|---:|---:|---:|---:|---:|
| SOL | 0.931250 | 0.677083 | 0.610677 | 0.800195 | 0.653754 | 0.611816 |
| PARAM | 0.919792 | 0.668403 | 0.643229 | 0.800130 | 0.650282 | 0.621094 |
| COMPUTE | 0.942708 | 0.659722 | 0.634115 | 0.845573 | 0.647027 | 0.607259 |

### 6.4 Comparaciones pareadas

| Contraste | Endpoint composition | Endpoint depth | AUC composition | AUC depth |
|---|---:|---:|---:|---:|
| SOL−PARAM | +0.008681 [0.001736, 0.015625] | −0.032552 [−0.042969, −0.019531] | +0.003472 [−0.001845, 0.007161] | −0.009277 [−0.015951, −0.000977] |
| SOL−COMPUTE | +0.017361 [0.006944, 0.028646] | −0.023438 [−0.039063, −0.009115] | +0.006727 [−0.004991, 0.017144] | +0.004557 [−0.001465, 0.011230] |

Train AUC: SOL−PARAM +0.000065 con IC que cruza cero; SOL−COMPUTE −0.045378,
IC [−0.054036, −0.038021].

Lectura: SOL tiene señal de endpoint composicional frente a ambos controles, pero no ventaja robusta
en toda la curva y pierde claramente en profundidad. No existe superioridad global.

![Endpoint y AUC V12 frente a controles estáticos](../artifacts/resource_controls_v12/resource_controls_summary.png)

## 7. Reproducibilidad e integridad

- 6/6 seeds completas en todas las condiciones;
- cero errores de ejecución;
- reruns SOL byte-exactos frente a checkpoints canónicos V12;
- payload científico exacto al excluir sólo wall/runtime;
- manifests de dataset/arena coincidentes;
- sidecars y hashes de checkpoints válidos;
- hashes pre/post evaluación congelada idénticos;
- cero writes K;
- cero acceso legacy/external;
- secuencia de índices de entrenamiento auditada con limitación explícita.

Estos checks elevan confianza en que el resultado fue ejecutado como se describe; no convierten un
discovery retrospectivo en confirmación.

## 8. Matriz de conclusiones

| Mecanismo/hipótesis | Resultado actual | Razón |
|---|---|---|
| C aporta señal composicional | `SUPPORTED_IN_CONTAMINATED_DISCOVERY` | deltas positivos entre modelos y within-checkpoint |
| C generaliza a toda profundidad | `INCONCLUSIVE_OR_NEGATIVE` | algebra depth no mejora; estáticos superan endpoint depth |
| T2 adaptativo supera T1 | `NOT_SUPPORTED` | efecto cero/mixto y pequeño negativo en composition |
| SOL supera estáticos globalmente | `NOT_SUPPORTED` | gana endpoint comp, pierde depth y train AUC vs compute |
| K mejora memoria | `NOT_TESTED` | cero writes/ocupación |
| FixedSlotBank produce plasticidad | `NOT_TESTED` | motor aislado del organismo |
| Retención/recovery robustos | `NOT_INFORMATIVE` | techo 1.0 sin gap |
| Generalización externa | `NOT_TESTED` | suite externa no definida/accedida |

## 9. Qué sí justifica V12

V12 justifica conservar la idea de dos corrientes P/C y avanzar hacia una prueba confirmatoria mejor
diseñada de C. También justifica simplificar o rediseñar A/T2 y atacar explícitamente profundidad. No
justifica afirmar que SOL completo ya supera redes estáticas, recuerda mediante K, hereda primitives
útiles o crece/poda estructura.

## 10. Próximas decisiones antes de confirmación

1. elegir arquitectura sin volver a optimizar sobre estos held-outs;
2. corregir el control C para igualar backward;
3. resolver el estimando T1/T2 y sus MACs de entrenamiento;
4. definir una prueba de profundidad con templates completamente nuevos;
5. estudiar K con writes bajo protocolo causal separado;
6. mantener estructura transaccional fuera de claims hasta conectarla;
7. congelar generador, templates, seeds, análisis y recursos antes de crear/abrir Arena confirmatoria;
8. definir y congelar la suite externa antes de descargarla.

## 11. Procedencia

| Recurso | SHA-256 |
|---|---|
| `configs/discovery.json` | `9d56075a98f449cfa99a0bde0f2e772a09d8e77e3fe17af2595e07fc30519b2f` |
| `configs/resource_grid_v12_r2.json` | `81366c4a6868848ad77af31f58313b08b6d6ea8bb453c60851214a3eb9d958d9` |
| `artifacts/canonical_v12/analysis/paired_analysis.json` | `f10583ad525125af407c914737dcca02bc290555f03d45c58d6508e79180a730` |
| `artifacts/resource_controls_v12/resource_match_v12_r2.json` | `774c3516d33df21dee569296243eea658d5c880aa243f04c3cd6ee67f51ee888` |
| `artifacts/resource_controls_v12/paired_analysis.json` | `e46d280decfe3aade1a3c3a3131364e265e6fe7a5bbda2448e4856bc92357140` |

Los hashes identifican los artefactos observados al redactar este informe. El análisis JSON es la
autoridad numérica si alguna cifra redondeada del Markdown difiere.
