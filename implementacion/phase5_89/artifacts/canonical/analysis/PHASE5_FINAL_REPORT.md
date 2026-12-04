# Phase 5 — informe científico final

Estado final: `P589_PHASE5_CROSS_MODAL_MEMORY_VALIDATED`.

## Qué se respondió

Phase 5 tenía dos preguntas pendientes. La primera era si la consolidación genética propuesta era
superior. La respuesta es **no con la evidencia actual**: en 5.85 ninguna variante Fisher, SI, EMA o
homeostática superó a `DUAL` en retención. `DUAL` se conserva por parsimonia, no porque se haya
demostrado óptimo universal.

La segunda era si genotipo, fenotipo y homeostasis podían producir memoria heredable al atravesar
texto, series temporales, visión, RL y entradas/salidas incompatibles. La respuesta final es **sí para
reaprendizaje causal del paquete sensorial**, bajo el protocolo no sellado usado aquí. En cuerpos
nuevos, con encoder central, fenotipo y cabezas emparejados, heredar sólo las vías sensoriales,
residuales y gates mejoró el AUC de reaprendizaje `+0.02202`, IC95%
`[+0.00857, +0.03663]`, y el efecto medio fue positivo en 5/6 familias.

## Trayectoria de evidencia

- **5.85:** 72 vidas de interferencia y 1.152 curvas de recuperación. `DUAL` fue suficiente; las
  consolidaciones más complejas no justificaron su costo. El genoma sí mantuvo efecto causal en cuerpo
  igual (`+0.05600` AUC) y cuerpo nuevo (`+0.18282`).
- **5.86:** el genoma monolítico plástico falló al cambiar de interfaces. La recuperación fue
  `−0.01014`; su core se coadaptaba a adaptadores fenotípicos que desaparecían al reiniciar el cuerpo.
- **5.87:** congelar el core y canonicalizar la entrada elevó la retención de `0.465` a `0.654`, pero
  las proyecciones aleatorias perdieron estructura modal y los compartimentos no ayudaron.
- **5.88:** órganos Conv1d/Conv2d/MLP produjeron recuperación favorable en 5/6 familias, significativa
  en texto y HAR, pero Acrobot dejó incierta la media global.
- **5.89:** una vía lineal heredable común a todos los controles más un residual modal neutro, tasa
  genética lenta y protección por etapas produjo el primer contraste global confirmatorio positivo.

## Resultado 5.89

El organismo seleccionado es `GATED_MODAL_STAGED`. Se mantiene `STAGED` por la regla preregistrada:
la variante sin congelación tuvo una media algo mayor, pero staged−unstaged fue `−0.00446`, IC95%
`[−0.02706, +0.01654]`; no existe inferioridad clara.

Métricas del organismo seleccionado:

- AUC de adquisición en texto+HAR: `0.59556`.
- AUC de adaptación en K49/CIFAR/CartPole/Acrobot: `0.14423`.
- Retención congelada de texto+HAR: `0.67619`.
- Score congelado medio en seis familias: `0.35890`.

Frente al genoma sensorial lineal, el residual modal fue seguro: efecto de adaptación `+0.00661`,
IC95% `[−0.00864, +0.02882]`, dentro del margen preregistrado `−0.01`, y positivo en 3/4 familias.
La retención fue equivalente: `−0.00138`, IC95% `[−0.00703, +0.00378]`.

Frente al cuerpo sin genoma igualado aproximadamente en capacidad, el score congelado mejoró
`+0.14096`, IC95% `[+0.08967, +0.19414]`. El control corporal adaptó más rápido a las familias nuevas
(`0.18108` frente a `0.14423`), pero olvidó mucho más las fuentes (`0.41817` frente a `0.67619`). La
ventaja genética demostrada es estabilidad y memoria global, no velocidad máxima en cada tarea nueva.

## Intervención causal por familia

Efecto AUC de heredar frente a reiniciar el paquete sensorial, manteniendo todo lo demás emparejado:

- Texto: `+0.01969`, IC95% `[+0.00756, +0.03377]`.
- HAR: `+0.00592`, IC95% `[−0.00170, +0.01376]`.
- K49 long-tail: `+0.00465`, IC95% `[+0.00266, +0.00662]`.
- CIFAR-100: `+0.00411`, IC95% `[+0.00202, +0.00643]`.
- CartPole: `−0.00111`, IC95% `[−0.01121, +0.00874]`.
- Acrobot: `+0.09885`, IC95% `[+0.02624, +0.18464]`.

Hay evidencia individual positiva en texto, K49, CIFAR-100 y Acrobot; HAR es compatible con una
mejora pequeña y CartPole con ausencia de efecto. Esto no autoriza afirmar superioridad uniforme.

## Qué se hereda y qué no

Se heredan seis vías sensoriales lineales, residuales Conv1d/Conv2d/MLP, gates de familia y un encoder
atención-residual compatible. No se heredan cabezas de clase, valores Q, ramas fenotípicas ni
optimizadores. El core histórico de 5.85 no fue superior a reiniciarlo en 5.89: efecto de score
`−0.00913`, IC95% `[−0.03699, +0.03126]`. Por tanto la memoria causal validada debe atribuirse al
paquete sensorial aprendido, no al core histórico.

## Límites

Los tests oficiales externos permanecieron sellados. Las evaluaciones usaron particiones fijas
derivadas de entrenamiento y episodios Gym con semillas preregistradas. Los scores absolutos de
CIFAR-100 y RL siguen lejos de representar rendimiento de estado del arte. No se probó zero-shot con
una modalidad jamás observada, ni transferencia a vocabularios, sensores o espacios de acción fuera
del contrato implementado. Homeostasis y crecimiento fueron auditables, pero esta campaña no aisló
una superioridad causal propia del podador.

Phase 5 queda concluida: hay evidencia suficiente para llevar el paquete sensorial heredable a la fase
siguiente, manteniendo `DUAL`, sin reintroducir compartimentos ni atribuir valor causal al core central.

