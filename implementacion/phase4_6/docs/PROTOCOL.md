# Protocolo preregistrado — Phase 4.6

Estado: **PREREGISTRADO, NO EJECUTADO**. Schema experimental `4.6.0`.

Este documento se congela antes del piloto y antes de ajustar el controlador. Una corrección técnica
posterior exige una enmienda fechada que declare qué cambió, por qué y si se observó algún resultado.
Los umbrales del gate no pueden cambiar después de abrir la evaluación congelada.

## Pregunta científica

Phase 4.5 mostró que la trayectoria dinámica de crecimiento es útil en Fashion-MNIST, pero también
que la heurística confunde adaptación rápida con utilidad de vida: sobrecreció en K49 y CIFAR-100,
perdió retención y casi nunca podó en vidas naturales.

Phase 4.6 pregunta si un controlador estructural pequeño, aprendido mediante exploración aleatoria
segura, puede decidir entre `NOOP`, `WIDEN`, `ADD_BLOCK` y `PRUNE` mejor que las heurísticas heredadas,
sin aprender los límites de seguridad y sin usar evaluación oficial para ajustarse.

La afirmación buscada es deliberadamente exigente:

> Un controlador congelado aprende cuándo actuar y cuándo abstenerse, mejora la utilidad de vida
> frente a la mejor heurística estructural de Phase 4, controla el coste y no reproduce el daño de
> transferencia observado en Phase 4.5.

No se considera éxito que el organismo crezca más, que obtenga sólo mayor exactitud instantánea o
que venza únicamente a `NO_GROWTH` en Fashion.

## Hipótesis preregistradas

- **H1 — decisión aprendida:** `LEARNED_SAFE` supera a `HEURISTIC_G20_DEV` en fitness escalar pareado
  sobre Fashion `T_META`.
- **H2 — abstención:** en K49 y CIFAR-100, `LEARNED_SAFE` evita la degradación relevante frente a
  `NO_GROWTH` y actúa menos que la heurística cuando la utilidad predicha es negativa.
- **H3 — utilidad más allá del azar:** `LEARNED_SAFE` supera a `RANDOM_SAFE` en al menos tres de las
  cinco familias evaluadas.
- **H4 — eficiencia:** la ventaja, si existe, no se explica sólo por parámetros finales; se mantiene
  frente a `STATIC_MATCHED` y no requiere más parámetros-paso que la heurística fuera del margen
  preregistrado.
- **H5 — poda selectiva:** la señal de redundancia permite escoger `PRUNE` para ramas dormidas sin
  escogerlo indiscriminadamente para ramas activas ni aceptar daño superior al límite duro.
- **H6 — regulación de aprendizaje:** añadir `g_learn20` al controlador congelado puede medirse como
  una ablación separada; no se atribuye al controlador ninguna ganancia exclusiva de ese bloque.

## Límites de la fase

- Se conserva `DynamicMLP`; no se introducen todavía convoluciones, atención, recurrencia, routing
  heterogéneo ni módulos de Phase 5.
- El controlador es ridge lineal por acción. No se ensayan arquitecturas alternativas después de
  observar la evaluación.
- El controlador escoge una acción estructural. Los morfismos, transferencias de optimizador,
  presupuestos, invariancia funcional, madurez, veto de daño y rollback siguen siendo mecanismos
  deterministas heredados de Phase 2–4.
- No se evoluciona el controlador en esta fase. Tampoco se actualiza durante la evaluación.
- Phase 4 y Phase 4.5 son entradas de sólo lectura. Sus artefactos congelados no se reescriben.

## Integridad de datos y procedencia

Antes del descubrimiento se registran hashes de configuración, protocolo, código, manifests,
snapshots fuente y freezes de Phase 4/4.5.

- **Fashion descubrimiento:** exclusivamente `T_EVO` del split congelado de Phase 1.
- **Fashion evaluación:** exclusivamente `T_META`, con pares de clases y seeds nuevos.
- **Texto y HAR descubrimiento:** `train` para aprendizaje y `development` como sonda diagnóstica.
- **Texto, HAR, K49 y CIFAR evaluación:** nacimientos y órdenes nuevos; `train` para aprendizaje y
  `development` para medición.
- Los splits denominados `validation` y los tests oficiales permanecen cerrados en todas las etapas.
- Los descriptores `sealed_test_descriptor` de los manifests no se materializan ni se invocan.
- K49 y CIFAR-100 no participan de ningún modo en descubrimiento, ajuste, normalización de features,
  elección de margen ni diagnóstico del controlador. Son familias cero-shot.

Texto y HAR son **generalización a streams nuevos de familias vistas**, no transferencia cero-shot.
Fashion `T_META` es un particionado de tareas retenido dentro de una familia vista. Cada conclusión
se reporta con esa distinción; no se llama universal a una media entre dominios.

## Etapa 0 — piloto técnico

El seed `46059` comprueba carga, determinismo, memoria, serialización, acción-máscara, rollback y
capacidad de recolectar las cuatro acciones. Puede usar vidas acortadas y artefactos separados.

El piloto sólo autoriza corregir errores de ejecución, no-finitud, discrepancias de schema,
imposibilidad de observar una acción o una estimación de recursos manifiestamente inviable. No puede
alterar hipótesis, reward, features, condiciones, seeds confirmatorios ni gate basándose en desempeño.

## Etapa 1 — descubrimiento por exploración aleatoria segura

### Política de recolección

Cada vida comienza desde pesos somáticos nuevos y usa `g_learn` neutral. En cada intervalo
diagnóstico se construye la máscara de acciones factibles y se sortea una acción usando los pesos
preregistrados. Las probabilidades se renormalizan sobre la máscara y se almacenan como propensión.

La exploración nunca salta las barreras duras. Una propuesta fuera del cap, inmadura, no finita,
funcionalmente inexacta o destructiva se rechaza y revierte. Rechazar no equivale a `NOOP`: se
registra como propuesta inválida y recibe la penalización correspondiente.

Para que la poda tenga ejemplos identificables, una fracción preregistrada de las vidas recibe una
rama residual exactamente dormida mediante un morfismo de función preservada. También se conservan
controles de ramas activas. Esta intervención pertenece sólo al descubrimiento y a la sonda dirigida;
no se confunde con poda espontánea en una vida ordinaria.

### Contexto congelado

El vector contiene, en este orden:

1. `plateau`;
2. `forgetting`;
3. `interference`;
4. `novelty`;
5. `age_fraction`;
6. `parameter_pressure`;
7. `compute_pressure`;
8. `redundancy`;
9. `recent_growth`;
10. `acquisition_slope`;
11. `retention_slope`.

Las magnitudes se calculan sólo con historia disponible hasta la decisión. Media, desviación y
clipping se ajustan una vez con descubrimiento y después se congelan. No se agregan features post hoc.

### Reward factual diferido

En cada checkpoint se registra el estado anterior, se sortea una acción factible y se observa el
estado alcanzado una ventana diagnóstica después. `NOOP` es un brazo aleatorio de control dentro de
la misma distribución exploratoria. Para cada decisión se conserva la propensión exacta después de
renormalizar los pesos sobre su máscara de acciones factibles. La etiqueta es:

```text
r = delta_oportunidad
    + 0.35 * delta_retencion
    + 0.20 * delta_adaptacion
    - 0.10 * coste_incremental
    - 2.00 * dano
```

Las deltas son cambios temporales factuales entre el estado anterior y el posterior a la decisión;
no son una comparación pareada entre dos futuros de ese mismo checkpoint. Oportunidad corrige el
score por azar de la familia: `(score - chance) / (1 - chance)`. El coste incremental combina
parámetros-paso y MACs normalizados en el horizonte. `dano` incluye exceso de pérdida de retención
sobre `0.01`, rollback, no-finitud o violación de invariancia; una transacción rechazada nunca se
presenta como aceptada.

El reward enseña utilidad condicional observada bajo una política aleatoria conocida. La
aleatorización y las propensiones permiten comparar brazos en distribución, pero este diseño no
identifica el efecto causal individual de una acción en un checkpoint concreto. El desempeño
absoluto se conserva como métrica, pero no permite que un dominio fácil domine el ajuste.

### Ajuste del controlador

Se ajusta una regresión ridge independiente por acción con intercepto e inverse-propensity weighting.
Los pesos son `min(1 / propensity, 10)` y se renormalizan a media uno antes del ridge; media y escala
de features usan la misma ponderación. Si falta una propensión, el ajuste falla. `ridge_alpha`, margen,
features y reward son fijos. La validación cruzada agrupada por vida se reporta como diagnóstico, no
elige hiperparámetros.

En despliegue se puntúan sólo acciones factibles. Se ejecuta una acción distinta de `NOOP` únicamente
si su utilidad predicha supera la de `NOOP` por el margen congelado. Un contexto fuera del soporte
de descubrimiento, una predicción no finita o la ausencia de acciones válidas fuerza `NOOP`.

Los seeds de reserva se consumen en orden sólo si no se alcanzan los mínimos preregistrados de
muestras. Al alcanzar los mínimos se detiene la recolección; no se mira ninguna métrica de evaluación.
Si se agotan sin cobertura, el controlador no se congela y la fase queda `DISCOVERY_INSUFFICIENT`.

## Freeze intermedio obligatorio

Antes de ejecutar una sola vida confirmatoria se escriben y hashean:

- dataset exploratorio completo con contextos, acciones, máscaras, propensiones y rewards;
- estadísticas de normalización;
- coeficientes e interceptos por acción;
- seeds efectivamente consumidos y cobertura por dominio/acción;
- config, protocolo, código, snapshots y manifests de entrada;
- diagnóstico agrupado de descubrimiento;
- estado RNG y versión de dependencias.

El archivo `controller_freeze.json` es inmutable. La evaluación rechaza un controlador cuyo hash no
coincida y rechaza un segundo intento en el mismo directorio canónico. No existe ajuste online,
refit, early stopping ni selección de checkpoint durante evaluación.

## Etapa 2 — evaluación congelada

### Familias

- `fashion_meta`: cinco tareas binarias con los pares `T_META` congelados;
- `text20`: cuatro tareas;
- `har`: tres tareas subject-disjoint;
- `k49lt`: siete tareas long-tail 100:1, cero-shot;
- `cifar100`: cinco tareas, cero-shot.

Cada condición usa common random numbers para inicialización, batches, replay, orden y probes dentro
de cada `(familia, source_seed, evaluation_seed)`. La unidad pareada primaria es esa vida. Los tres
`source_seed` de Phase 4 se incluyen siempre; no se escoge el mejor linaje.

### Condiciones

- `LEARNED_SAFE`: controlador ridge congelado, `g_learn` neutral y ejecutores seguros comunes.
- `LEARNED_SAFE_G20_LEARN`: misma política congelada, reemplazando sólo `g_learn` por el bloque `g20`
  del linaje pareado. Es una ablación, no una segunda política candidata.
- `HEURISTIC_G20_DEV`: `g_dev20 + g_learn0`, el tratamiento estructural más fuerte de Phase 4.5.
- `HEURISTIC_NEUTRAL`: heurística con `g_dev0 + g_learn0`.
- `NO_GROWTH`: misma red y aprendizaje neutral, con acciones estructurales deshabilitadas externamente.
- `RANDOM_SAFE`: misma máscara, primitives, cooldown y presupuesto de decisiones, con la política
  aleatoria preregistrada; no puede eludir seguridad.
- `STATIC_MATCHED`: aprendizaje neutral y red estática cuyo ancho inicial minimiza la diferencia de
  parámetros respecto a los parámetros finales de su `LEARNED_SAFE` pareado. Se ejecuta en una
  segunda pasada determinista, sin realimentar al controlador.
- `G20_LEARN_ONLY`: acciones deshabilitadas y `g_learn20`, para aislar regulación de aprendizaje.

Todas reciben los mismos pasos y experiencia. Se reportan parámetros finales, parámetros-paso,
MACs, tiempo y VRAM; igualar parámetros finales no se presenta como igualdad de cómputo.

### Sonda de poda congelada

Después del freeze, y sin ajustar el controlador, se presentan pares con una rama residual dormida
y una rama activa de magnitud controlada. Se mide elección de `PRUNE`, aceptación transaccional,
daño y falsos positivos. El resultado dirigido se reporta aparte de las podas naturales.

## Métricas y análisis

Endpoints por vida:

- balanced accuracy o accuracy según manifest, y oportunidad sobre azar;
- adaptación/AUC, retención y olvido;
- fitness escalar heredado: `0.30 performance + 0.25 adaptation + 0.20 retention
  - 0.15 cost - 0.10 instability`;
- reward predicho y realizado por acción, calibración y soporte por propensión;
- conteo, momento, aceptación y rollback de cada acción;
- parámetros finales, parámetros-paso, MACs, segundos y peak VRAM;
- tasa de `NOOP`, contextos OOD, propuestas inválidas y daño máximo.

Se conservan todas las vidas. Se publican deltas pareadas, media, desviación, mediana, IC bootstrap
pareado 95% con 10 000 remuestreos y fracción de signos positivos. Los intervalos se agrupan por
`(source_seed, evaluation_seed)` y nunca por checkpoints internos tratados como réplicas.

Los cinco dominios se muestran individualmente. Un macro-promedio es secundario y se acompaña por el
peor dominio. La ablación `LEARNED_SAFE_G20_LEARN` no reemplaza el contraste primario.

## Gate P4.6

Todos los requisitos de integridad son obligatorios:

1. controlador y entradas coinciden con el freeze, y no se abrió test ni `validation`;
2. 100% de vidas finitas; cero transacciones aceptadas sobre cap o tolerancia funcional;
3. todo exceso de daño se revirtió y ninguna evaluación modificó el controlador;
4. CRN, cobertura, conteos y artefactos completos para todas las condiciones.

Superada la integridad, el gate científico requiere **simultáneamente**:

1. media pareada `LEARNED_SAFE - HEURISTIC_G20_DEV > 0` en fitness Fashion `T_META`;
2. `LEARNED_SAFE - RANDOM_SAFE > 0` en al menos tres de cinco familias;
3. en K49 y CIFAR, `LEARNED_SAFE - NO_GROWTH >= -0.01` en fitness medio en cada familia;
4. media de parámetros-paso de `LEARNED_SAFE` no superior a 105% de `HEURISTIC_G20_DEV` al
   macro-promediar razones pareadas;
5. `LEARNED_SAFE` supera a `STATIC_MATCHED` en al menos 50% de los pares Fashion;
6. en la sonda, poda de al menos 70% de ramas dormidas, falsos positivos sobre ramas activas no
   superiores a 10% y cero poda aceptada con daño `> 0.01`.

El gate puede fallar aunque exista una mejora interesante. El veredicto distinguirá:

- `P4_6_PASSED`: integridad y seis criterios científicos;
- `PARTIAL_POSITIVE`: integridad, evidencia útil, gate incompleto;
- `NEGATIVE_VALID`: ejecución íntegra sin ventaja aprendida;
- `INVALID`: integridad rota;
- `DISCOVERY_INSUFFICIENT`: cobertura insuficiente antes del freeze.

No se suavizan márgenes ni se eliminan dominios post hoc. Un fracaso informa el diseño de Phase 5;
no autoriza a usar los datos confirmatorios como nuevo conjunto de entrenamiento dentro de Phase 4.6.

## Recursos y paralelismo

Las vidas son independientes y pueden distribuirse entre workers GPU. Cada seed fija todos sus RNG;
la escritura se hace por shards y se fusiona de forma ordenada. Se reserva holgura de VRAM y el
scheduler pausa lanzamientos nuevos si cruza el umbral configurado. Ajuste ridge, hashes y análisis
se ejecutan en CPU. Paralelizar no cambia condiciones, seeds ni orden lógico del freeze.

## Criterio de avance a Phase 5

`P4_6_PASSED` permite llevar el controlador seguro como baseline aprendido a Phase 5. Un resultado
parcial también puede justificar Phase 5, pero obliga a declarar qué mecanismo queda abierto. En
ningún caso se eliminan cap, invariancia, rollback o veto de daño: Phase 4.6 aprende decisión; no
aprende seguridad.
