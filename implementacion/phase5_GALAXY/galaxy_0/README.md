# Phase 5-GALAXY.0 — Puente de implantación aprendida

GALAXY.0 responde una pregunta que SOL.1 dejó abierta: **¿puede un controlador aprender a
seleccionar e implantar una habilidad estructural conocida sin recibir el nombre de la tarea?**

Esta fase no genera todavía redes libres. Conserva la ABI `[B,8,48]`, el genoma, las habilidades
y la arena mecanística de SOL.1 como dependencias de sólo lectura. Sobre ellas añade:

- ensayos factuales pareados para `NOOP` y cada habilidad ABI-compatible;
- una firma funcional sin identificadores de tarea, familia, dataset, programa o muestra;
- un ensemble neuronal que aprende utilidad por acción y cuantifica incertidumbre;
- soporte mínimo, envelope OOD y fallback conservador a `NOOP`;
- activación pequeña únicamente en un gemelo candidato;
- commit/rollback por utilidad factual y daño de endpoint;
- comparadores `NOOP`, aleatorio seguro, heurística por layout y oráculo sólo diagnóstico;
- evaluación en semillas separadas y bootstrap pareado por semilla.

La fase se denomina *bridge discovery*: incluso si supera sus gates, autoriza GALAXY.1
(lenguaje generativo acotado), no una afirmación de superioridad general ni Phase 6.

## Ejecución

```bash
cd implementacion/phase5_GALAXY/galaxy_0
PHASE5_GALAXY0_ACK=RETROSPECTIVE_DISCOVERY \
  ./scripts/run_discovery.sh
```

Los resultados quedan en `artifacts/discovery_v1/`. El script rehúsa sobrescribir una campaña.
Toda la ejecución usa el entorno mamba `ml-repro-pytorch`.

## Gates

GALAXY.0 sólo queda mecánicamente resuelta si el controlador aprendido:

1. realiza commits estructurales en al menos 20% de las celdas;
2. mantiene OOD ≤10% y fallback ≤25%;
3. supera la exactitud de selección aleatoria;
4. obtiene una ventaja de utilidad pareada sobre `NOOP` cuyo IC95 bootstrap queda sobre cero.

El oráculo no participa de esos gates y el conjunto heredado de SOL.1 sigue siendo
retrospectivo/contaminado.
