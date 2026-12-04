# Phase 5-SOL.1 — Genoma regulatorio de primitivas

Phase 5-SOL.1 estudia una pregunta más fuerte que Phase 5-SOL: **¿puede un genoma
heredable aprender qué habilidades tipadas expresar, dónde implantarlas, cuánto
plastificarlas y cuándo retirarlas para construir un fenotipo útil?**

Esta carpeta es una línea experimental nueva. No modifica ni reinterpreta los artefactos
congelados de `phase5_sol`, `phase5_89` o las fases previas.

## Estado

- Arquitectura, linaje v3 y motores experimentales: `IMPLEMENTED_AND_TESTED`.
- Réplicas multisemilla: `LOCKED_NOT_RUN`.
- Una semilla técnica de memoria (`59203`) fue observada para depurar el mecanismo y se
  excluye de toda inferencia posterior; las semillas bloqueadas son `59301`–`59312`.
- Confirmación: `NOT_PREREGISTERED` y datos externos `SEALED_NOT_ACCESSED`.
- Evidencia histórica: catálogo auditable de Phase 5/5.85/5.86/5.89/SOL V12, sólo como
  antecedente descriptivo donde no existe un rerun común.

## Hipótesis

Un genoma regulatorio lento, combinado con un fenotipo rápido, puede superar a un cuerpo
sin regulación heredada en adaptación, retención y reaprendizaje con parámetros residentes,
MACs, interacciones y coste de búsqueda pareados.

La arquitectura separa:

1. **ADN**: contratos tipados y programas inmutables de genes.
2. **Genoma**: pesos/prototipos lentos, priors de expresión y política de desarrollo.
3. **Fenotipo**: adapters, cabezas, routing rápido y memoria episódica de una vida.
4. **Germline commit**: sólo una mejora causal y segura puede heredarse.

Las habilidades se preasignan para conservar forma `[B, T, D]`: identidad, residual,
Conv1d causal, Conv2d grid, atención global/causal y memoria gated. Una activación nace
neutral mediante un residual con gate cerrado. Seleccionar una macro no se confunde con
componer sus átomos.

## Control del desarrollo

- Un bandit contextual con incertidumbre compara cada expresión contra un gemelo `NOOP`
  desde el mismo checkpoint, datos y RNG.
- Un RL conservador de opciones decide `MATURE`, `PROTECT`, `DORMANT`, `PRUNE` o
  `ROLLBACK` en horizontes demorados.
- Un PPO recurrente enmascarado aprende entre vidas con restricciones Lagrangianas
  separadas para daño, cómputo y churn. Hereda política/soporte/duales, nunca su optimizador
  ni su hidden recurrente.
- En CartPole y Acrobot, un DQN fresco elige las acciones del ambiente; el PPO sólo modifica
  el plan estructural lento. Así, habilidad para controlar y habilidad para desarrollarse
  no quedan confundidas.
- Su reward estructural usa retornos episódicos completados y crédito demorado; no usa la
  recompensa constante de un bloque ni relojes de entrenamiento. Opciones sin semántica de
  estado (`REUSE`, `MATURE`, `PROTECT`) se enmascaran en este piloto.
- `NOOP` siempre está disponible; acciones fuera de soporte vuelven a la política segura.
- Accuracy, daño, churn, parámetros, MACs, VRAM e interacciones se guardan por separado.

## Bloques experimentales

- **SOL.1-A:** capacidades tipadas y memoria episódica que cruza llamadas reales.
- **SOL.1-B:** linajes de cuerpos frescos y ecología de texto, visión, HAR y control.
- **SOL.1-C:** mutación transaccional del ADN regulatorio y archivo Pareto.
- **SOL.1-D:** RL online real en CartPole/Acrobot con DQN interno y PPO estructural.
- **Control de recursos:** atención SOL.1 frente a sham sin primitivas y MLPs igualados por
  parámetros o MAC, seleccionados sin mirar resultados.

Cada bloque publica artifacts inmutables y análisis pareado, pero sigue siendo discovery
retrospectivo. La comparación con la Phase 5 normal no se obtiene copiando sus números: el
catálogo distingue referencias históricas, puentes parciales y baselines ejecutables.

El protocolo completo está en [docs/PROTOCOL.md](docs/PROTOCOL.md) y las amenazas en
[docs/THREATS_TO_VALIDITY.md](docs/THREATS_TO_VALIDITY.md).
