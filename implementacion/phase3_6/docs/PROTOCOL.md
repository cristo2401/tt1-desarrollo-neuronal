# Phase 3.6 — protocolo pretest de memoria estructural

Estado inicial: `DESIGN_FROZEN_BEFORE_CANONICAL_TRAINING`.

## Hipótesis

H1. Un organismo con crecimiento estructural retendrá más tareas que una red secuencial pequeña.

H2. La memoria consciente de poda reducirá forgetting frente al mismo crecimiento sin protección,
sin necesitar conservar todas las ramas.

H3. Aunque el endpoint de una tarea antigua caiga, el organismo final necesitará menos pasos y MACs
que una red reiniciada para recuperar 90%, 95% y 100% de su resultado original.

H4. La condición estática grande determinará qué fracción de la ventaja procede de capacidad total
y no del momento de crecimiento.

## Streams

- `text20_ci4`: cuatro tareas de cinco clases, vocabulario/cabeza global de 20 clases.
- `har_ci3`: tres tareas de dos actividades, entrada/cabeza global de seis clases.
- `cifar100_ci5`: cinco tareas de veinte clases, entrada/cabeza global de cien clases.

Las clases se permutan por semilla canónica antes de agruparse. La identidad de tarea se conoce sólo
para construir minibatches y calcular métricas; no se entrega al modelo en inferencia. Es un
protocolo class-incremental con cabeza compartida.

Train alimenta actualizaciones; development alimenta diagnóstico, matrices de adquisición y metas de
recuperación. Validation no se carga durante adquisición/reaprendizaje y constituye el holdout de la
pasada congelada. Los tests oficiales de Phase 3.5 no se reutilizan.

## Condiciones pareadas

- `ADAPTIVE_PRUNE`: crecimiento de ramas y poda por ablación sobre todas las tareas vistas.
- `ADAPTIVE_GROW_ONLY`: mismo disparador y presupuesto, sin poda.
- `STATIC_SMALL`: sólo el núcleo inicial.
- `STATIC_LARGE`: todas las ramas permitidas existen desde el inicio.

Cada nueva rama es un MLP residual en espacio de logits, con su última capa inicializada en cero; su
inserción preserva exactamente la función. La poda elimina una rama del forward y del optimizer. Su
estado se guarda como tombstone sólo para auditoría y no cuenta como parámetro activo.

## Presupuesto y disparador

El núcleo usa ancho 8. Las ramas candidatas tienen anchos `[16, 32, 64, 128, 256, 512]`. Se permite
crecer incluso con brecha train-development alta: esta fase observa overfitting en lugar de usarlo
como veto. El crecimiento exige underfitting+plateau o una pérdida relativa ≥10% en tareas previas,
dos ventanas y cooldown. La presión de memoria se calcula sólo con development.

La poda sólo se acepta si la ablación no reduce ninguna tarea vista más que la tolerancia fijada
(1 pp en texto/HAR y 2 pp en CIFAR-100). Se
registran daño máximo, daño medio, tarea de nacimiento, edad, parámetros y MACs de cada rama.

## Pasadas

1. **Adquisición:** entrenamiento `T1→...→Tn`; checkpoint y matriz development después de cada tarea.
2. **Inferencia congelada:** checkpoint final sobre todas las tareas de validation en orden original,
   inverso y aleatorio; cero gradientes, mutaciones o cambios de buffers. Cada orden debe producir la
   misma matriz dentro de `1e-8`.
3. **Reaprendizaje:** copias independientes del checkpoint final se ajustan por tarea. Se comparan con
   `SCRATCH_SMALL` y `SCRATCH_SAME_ANATOMY`; el ahorro se informa frente a ambos. Se miden pasos/MACs
   para recuperar 90/95/100% del score
   diagonal de adquisición. No se abre validation durante esta pasada.

## Métricas primarias

- average final accuracy, forgetting, backward transfer y forward transfer;
- retention ratio por tarea;
- recovery steps/MACs y relearning savings frente a scratch;
- parámetros activos/asignados, ramas, MACs, GPU-seconds y VRAM;
- daño de poda, utilidad post-crecimiento y exactitud funcional de mutaciones.

## Campaña canónica

Semillas `5101–5105`, cuatro condiciones y tres streams: 60 vidas de adquisición. Pilotos usan
`5001` y no forman parte del resultado. Ningún umbral cambia después de comenzar la campaña.

## Criterio de evidencia

Se informa media, desviación e IC95% pareado por semilla. Cinco semillas permiten calificar una señal,
no afirmar universalidad. La fase es técnicamente aprobada sólo con cero NaN, restauraciones fallidas,
accesos prematuros al holdout o discrepancias dependientes del orden de inferencia.
