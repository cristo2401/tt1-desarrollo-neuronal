# Protocolo pretest — extensión multidominio de Phase 3.5

## Objetivo

Determinar si el diagnóstico de capacidad de Phase 3.5 se comporta de manera coherente fuera de una
sola tarea visual estacionaria. El resultado CIFAR-10 previo queda intacto: esta extensión usa nuevos
tests sellados, nuevos run IDs y schema `3.5.1`.

## Escenarios congelados

| Escenario | Dominio | Dificultad que aísla | Métrica primaria |
|---|---|---|---|
| `text20` | texto, 20 Newsgroups | alta dimensionalidad dispersa y 20 temas | balanced accuracy |
| `har` | serie temporal UCI-HAR | nueve sensores × 128 pasos y sujetos no vistos | balanced accuracy |
| `k49lt` | visión desequilibrada | 49 clases, long-tail exacto 100:1 | balanced accuracy |
| `cifar100` | visión difícil | 100 clases naturales | balanced accuracy |
| `cartpole` | RL | control, recompensa densa y horizonte 500 | retorno normalizado |
| `acrobot` | RL | control subactuado y recompensa demorada | retorno normalizado |

En 20 Newsgroups se eliminan headers, footers y citas. TF-IDF se ajusta sólo en train. UCI-HAR usa
las señales inerciales crudas; train/development/validation no comparten sujetos. K49-LT reserva
development y validation balanceados antes de aplicar cupos exponenciales a train. Todas las
normalizaciones se estiman sólo con train.

## Diseño causal

Cada escenario supervisado compara cinco condiciones por semilla: `ADAPTIVE`, `STATIC_SMALL`,
`STATIC_FINAL`, `STATIC_COMPUTE` y `YOKED_COMPUTE`. Los controles se derivan exclusivamente de la
vida adaptativa pareada. Yoked conserva acciones, anatomía final y MACs, pero desplaza los momentos
sin usar diagnóstico. Static-compute usa una anatomía fija de la misma familia que aproxima los MACs
acumulados con error máximo de 0,5%.

RL usa las mismas cinco condiciones, igual número de interacciones, optimizer steps, replay y seeds
de entorno. Las acciones estructurales sólo afectan la red Q; la política de exploración, el target
network y los lotes de replay permanecen pareados.

Las vidas nacen en el primer ancho de su ladder. Se permiten `WIDEN` y, después del ancho máximo,
bloques residuales identity-preserving. Cada mutación debe preservar predicción, migrar AdamW,
restaurar checkpoint y respetar el límite de ocho millones de parámetros.

## Semillas, pilotos y tests sellados

Los pilotos usan seed 4001 y pueden ajustar únicamente estabilidad numérica, duración insuficiente o
una señal incapaz de producir ninguna decisión. No seleccionan checkpoints ni miran tests. La
campaña canónica usa seeds `[4101, 4102, 4103, 4104, 4105]` en todas las condiciones.

Cada test supervisado se carga una sola vez después de completar sus 25 vidas, congelar el análisis
de validation y registrar run IDs. En RL, los seeds de evaluación final quedan reservados y se usan
una sola vez después del mismo freeze. Toda condición se reporta, incluso si contradice la hipótesis.

## Hipótesis e interpretación

1. Crecer debe superar a `STATIC_SMALL` cuando existe presión de capacidad; abstenerse también es un
   resultado válido si la tarea no la produce.
2. `ADAPTIVE > STATIC_COMPUTE` es la prueba estricta de valor más allá de gastar cómputo.
3. `ADAPTIVE > YOKED_COMPUTE` prueba información en el momento del crecimiento.
4. En K49-LT la evidencia debe aparecer en balanced accuracy y macro-F1, no sólo accuracy global.
5. En RL debe mejorar el retorno holdout, no solamente reducir TD loss.

Se reportan diferencias pareadas e IC95% por escenario, AUC de aprendizaje, parámetros-paso, MACs,
VRAM, crédito local de crecimiento y conteo de signos entre dominios. Cinco semillas no justifican
afirmaciones universales; una ventaja ausente o invertida se conserva como límite de generalidad.
