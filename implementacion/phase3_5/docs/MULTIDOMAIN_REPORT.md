# Phase 3.5 multidominio — informe científico final

Fecha de cierre: 20 de agosto de 2026.

## Pregunta

¿El organismo decide **cuándo y cuánto crecer** de una forma útil cuando cambia el dominio, o las
mejoras se explican sólo por terminar con más parámetros o gastar más cómputo?

Esta extensión no modifica ni sustituye la campaña CIFAR-10 original. Añade seis escenarios
preespecificados y conserva el mismo motor transaccional de Phase 2 y el diagnóstico de Phase 3.
No se entrenó Phase 4.

## Diseño congelado

- seis escenarios: texto, serie temporal, visión desequilibrada, visión difícil y dos problemas de
  aprendizaje por refuerzo;
- cinco condiciones: `ADAPTIVE`, `STATIC_SMALL`, `STATIC_FINAL`, `STATIC_COMPUTE` y
  `YOKED_COMPUTE`;
- cinco semillas canónicas pareadas (`4101`–`4105`): 150 vidas en total;
- selección, ajustes y conclusiones primarias usando sólo development/validation;
- congelación de protocolo, código, registro y checkpoints antes del test;
- una única apertura de cada conjunto de test, registrada por seis locks independientes;
- balanced accuracy como métrica primaria supervisada y retorno normalizado en RL;
- endpoint y área bajo la curva (AUC) separados para no confundir resultado final con velocidad de
  aprendizaje.

El protocolo inmutable es [MULTIDOMAIN_PROTOCOL.md](MULTIDOMAIN_PROTOCOL.md). El registro contiene
150 resúmenes con hash y la auditoría confirmó un único hash de fuente y de protocolo.

## Datos locales

| Escenario | Dominio | Preparación sin fuga | Train / dev / validation | Test |
|---|---|---|---:|---|
| `text20` | texto, 20 Newsgroups | TF-IDF de 4.096 rasgos ajustado sólo con train; headers, footers y citas removidos | 9.050 / 1.130 / 1.134 | partición oficial by-date |
| `har` | señales temporales, UCI HAR | 9 canales × 128 pasos; sujetos disjuntos; z-score sólo desde train | 5.352 / 1.036 / 964 | sujetos oficiales de test |
| `k49lt` | visión desequilibrada | long-tail determinista IR=100:1 desde K49 train; dev/validation balanceados; ponderación inverse-sqrt | 43.326 / 4.900 / 4.900 | K49 oficial |
| `cifar100` | visión difícil, 100 clases | split estratificado; z-score por canal sólo desde train | 40.000 / 5.000 / 5.000 | CIFAR-100 oficial |
| `cartpole` | RL | DQN Double, replay y target network; seeds de validación separados | 40.000 pasos por vida | 100 episodios nuevos por modelo |
| `acrobot` | RL y crédito temporal | DQN Double, replay y target network; seeds de validación separados | 80.000 pasos por vida | 100 episodios nuevos por modelo |

Los manifiestos locales guardan hashes SHA-256 del origen, la transformación y el archivo preparado:
`data_multidomain/{text20,har,k49lt,cifar100}/manifest.json`. Los datos preparados ocupan 880 MiB.
Los entornos Gymnasium son generativos y no requieren descargar episodios pregrabados.

## Resultado de test sellado

Las diferencias son `ADAPTIVE − control`, calculadas de forma pareada por semilla. En supervisado se
reporta balanced accuracy; en RL, retorno normalizado. `pp` significa puntos porcentuales.

| Escenario | ADAPTIVE | Δ pequeña | Δ cómputo | Δ final | Δ yoked | Dictamen |
|---|---:|---:|---:|---:|---:|---|
| `text20` | 0,4932 | 0 | 0 | 0 | 0 | abstención reproducible |
| `har` | 0,7750 | 0 | 0 | 0 | 0 | abstención reproducible |
| `k49lt` | 0,5083 | +16,13 pp | +4,67 pp | +0,21 pp | +1,53 pp | crecimiento útil; timing no resuelto |
| `cifar100` | 0,2372 | +11,11 pp | +3,93 pp | +2,27 pp | +1,67 pp | positivo en endpoint más allá de capacidad, cómputo y timing |
| `cartpole` | 0,2598 | +0,0653 | +0,0946 | +0,0987 | +0,0428 | media favorable, alta varianza; inconcluso |
| `acrobot` | 0,6659 | +0,2291 | −0,0745 | −0,3258 | +0,2616 | inestable; peor que los estáticos justos en media |

En CIFAR-100, los IC95% pareados del endpoint son positivos frente a los cuatro controles:

- vs `STATIC_SMALL`: `[+0,1010, +0,1213]`;
- vs `STATIC_COMPUTE`: `[+0,0320, +0,0467]`;
- vs `STATIC_FINAL`: `[+0,0047, +0,0407]`;
- vs `YOKED_COMPUTE`: `[+0,0100, +0,0233]`.

Esto es evidencia de un beneficio del **momento diagnosticado** en el endpoint de este escenario. No
es evidencia de superioridad global: en validation, la AUC de CIFAR-100 fue menor que la de los
controles igualados, por lo que el organismo termina mejor pero concede capacidad demasiado tarde.

En K49LT, la ventaja frente al control de cómputo también se replica en test
`+0,0467 [0,0357, 0,0577]`; sin embargo, los intervalos frente a tamaño final y yoked cruzan cero.
Podemos afirmar que el crecimiento rescata capacidad insuficiente y usa el cómputo eficazmente, pero
no que el criterio online sea mejor que otro calendario con la misma anatomía.

En RL, ningún intervalo pareado frente a los controles justos excluye cero. Los retornos medios de
test sin exploración fueron:

| Escenario | ADAPTIVE | SMALL | COMPUTE | FINAL | YOKED |
|---|---:|---:|---:|---:|---:|
| CartPole | 129,9 | 97,2 | 82,6 | 80,5 | 108,5 |
| Acrobot | −220,3 | −316,6 | −187,8 | −81,6 | −330,2 |

## Anatomías aprendidas

- Texto: cinco abstenciones, 32.956 parámetros finales.
- HAR: cinco abstenciones, 9.278 parámetros finales.
- K49LT: tres vidas terminaron en ancho 32 (26.737 parámetros) y dos en ancho 16 (13.393).
- CIFAR-100: cuatro vidas llegaron a ancho 512 (1.624.676 parámetros) y una a 256 (812.388).
- CartPole: cuatro vidas llegaron a ancho 256 + un bloque (133.378 parámetros); una nunca creció y
  quedó en 30 parámetros.
- Acrobot: dos rutas compactas terminaron en ancho 32/16 (323/163 parámetros) y tres crecieron hasta
  ancho 256 + un bloque (134.147 parámetros).

El máximo observado fue 1.624.676 parámetros. En las 150 vidas hubo 91 mutaciones adaptativas y 91
reproducciones yoked, cero rollbacks, cero valores no finitos y cero restauraciones fallidas. El pico
atribuible al proceso fue sólo 0,145 GiB de VRAM; los límites dejaron al menos 8 GiB de reserva.

## Qué aprendimos

1. **El organismo sabe abstenerse.** Texto y HAR no generaron presión persistente suficiente; las
   cinco condiciones quedaron idénticas. No crecer es una decisión válida, aunque estos escenarios
   no identifican causalmente el controlador.
2. **La capacidad sí era una limitación en visión difícil y desbalanceada.** Crecer mejoró mucho
   frente a redes pequeñas en K49LT y CIFAR-100.
3. **CIFAR-100 aporta la evidencia causal más fuerte.** La ventaja de endpoint sobrevivió a controles
   por tamaño, cómputo y calendario en las cinco semillas y en el test sellado.
4. **La eficiencia temporal sigue pendiente.** En CIFAR-100, el endpoint mejora mientras la AUC
   empeora. El controlador detecta la necesidad, pero reacciona tarde.
5. **El diagnóstico actual no transfiere robustamente a RL.** CartPole tuvo una semilla con error TD
   creciente que nunca activó crecimiento. Acrobot tuvo expansiones 4→256+bloque prematuras: en una
   semilla el adaptativo y su yoked colapsaron, mientras las redes estáticas aprendieron.
6. **Preservar logits no garantiza preservar el aprendizaje de una política.** En RL también cambian
   target network, distribución del replay y datos futuros. Una mutación localmente exacta puede
   alterar la estabilidad global de Q-learning.

## Mejoras científicas recomendadas

Antes de usar evolución poblacional para optimizar este mecanismo:

1. separar presión de **capacidad** de inestabilidad de **optimización** usando rank efectivo,
   saturación, error TD calibrado y desacuerdo entre ensembles;
2. añadir una transacción específica de RL: clonar online/target, congelar brevemente target y replay,
   evaluar políticas sombra en seeds de desarrollo y hacer rollback si cae retorno o aumenta el
   error de Bellman;
3. usar una tasa máxima de crecimiento por horizonte y un estado de cuarentena después de cada
   mutación para impedir cascadas 4→256;
4. optimizar el tiempo de concesión de capacidad con una utilidad que combine endpoint, AUC y MACs,
   no sólo mejora final;
5. repetir RL con al menos 10–20 semillas antes de afirmar transferencia, y añadir un entorno visual
   o parcialmente observable;
6. mantener estos baselines MLP para causalidad, pero agregar frontends apropiados al dominio
   (convolucional, temporal y textual) en una extensión separada para no confundir arquitectura con
   política estructural.

## Auditoría y artefactos

- validación congelada: `artifacts/multidomain/canonical_20260820/aggregate_validation.json`;
- test por escenario: `sealed_{text20,har,k49lt,cifar100,cartpole,acrobot}.json`;
- marcador irreversible: `MULTIDOMAIN_FROZEN.json`, estado
  `MULTIDOMAIN_ALL_TESTS_OPENED_ONCE`, seis contadores en 1;
- gráficas: `paired_endpoint_deltas.png` y `performance_compute.png`;
- registro canónico: `artifacts/multidomain/canonical_registry.json`;
- verificación: Ruff, Mypy estricto y 17/17 tests aprobados después de la campaña.

## Dictamen

`TECHNICALLY_APPROVED_SCIENTIFICALLY_DOMAIN_QUALIFIED`.

La Phase 3.5 demuestra de forma reproducible que el motor puede abstenerse, crecer desde decenas de
parámetros hasta 1,62 millones y superar controles justos en el endpoint de CIFAR-100. No demuestra
que la política actual sea universal: su timing es lento en visión y puede ser destructivo en RL.
Ésta es una base mucho más fuerte para diseñar la siguiente política o para permitir que Phase 4 la
evolucione, siempre que la robustez RL sea un objetivo y no se dé por resuelta.
