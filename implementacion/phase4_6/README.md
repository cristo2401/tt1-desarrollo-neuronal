# Phase 4.6 — controlador estructural aprendido y seguro

Estado actual: **preregistrada, todavía sin resultados**.

Phase 4.6 convierte la evidencia causal de Phase 4.5 en un primer algoritmo aprendido para decidir
`NOOP`, `WIDEN`, `ADD_BLOCK` o `PRUNE`. La política se ajusta con exploración aleatoria segura en
Fashion `T_EVO`, texto y HAR; luego se congela y se evalúa, sin refit, en Fashion `T_META`, texto,
HAR, K49 long-tail y CIFAR-100.

Las fórmulas existentes no se eliminan. Conservan cap de parámetros, invariancia funcional,
madurez, veto de daño, rollback y contabilidad. El nuevo ridge por acción sólo aprende la utilidad
esperada de una decisión dentro de ese espacio seguro.

## Diseño en una vista

```text
exploración RANDOM_SAFE
Fashion EVO + Text20 + HAR
          │
          ▼
reward factual diferido; NOOP como brazo aleatorio
          │
          ▼
ridge por acción + normalización congelada
          │
          ▼
controller_freeze.json
          │
          ▼
evaluación sin updates
Fashion META + Text20 + HAR + K49 + CIFAR-100
          │
          ▼
heurísticas / no-growth / random / estática / g_learn
```

Los detalles, hipótesis y gate inmutables están en
[`docs/PROTOCOL.md`](docs/PROTOCOL.md); todos los seeds y parámetros en
[`configs/canonical.yaml`](configs/canonical.yaml).

## Controles principales

- `LEARNED_SAFE`: controlador congelado y aprendizaje neutral.
- `HEURISTIC_G20_DEV`: mejor bloque estructural heredado de Phase 4.5.
- `HEURISTIC_NEUTRAL` y `NO_GROWTH`: heurística neutral y ablación estructural externa.
- `RANDOM_SAFE`: azar con exactamente las mismas barreras y primitives.
- `STATIC_MATCHED`: capacidad final pareada, disponible desde el comienzo.
- `LEARNED_SAFE_G20_LEARN` y `G20_LEARN_ONLY`: separan el aporte de regulación de aprendizaje.

El resultado sólo será positivo si mejora decisión y eficiencia sin reintroducir el sobrecrecimiento
de K49/CIFAR ni aceptar podas destructivas. No se abrirán tests oficiales ni splits `validation`.

## Estructura prevista de artefactos

```text
artifacts/
├── pilot_46059/                  # sólo diagnóstico técnico
├── discovery/
│   ├── transitions.jsonl         # acciones random, propensiones y reward diferido
│   ├── controller.json           # coeficientes y normalización
│   └── controller_freeze.json    # freeze obligatorio antes de evaluar
└── canonical/
    ├── shards/                    # vidas paralelas, una escritura por worker
    ├── lives.jsonl
    ├── pruning_probe.json
    ├── manifest.json
    └── analysis/
```

No debe crearse `artifacts/canonical/` antes de que exista un freeze intermedio válido. Los artefactos
de Phase 4 y Phase 4.5 son de sólo lectura.

## Entorno

Se usa el entorno Mamba existente:

```bash
mamba run -n ml-repro-pytorch python -m pytest
mamba run -n ml-repro-pytorch ruff check .
mamba run -n ml-repro-pytorch mypy src
```

La campaña admite cuatro workers de vidas independientes, con seeds explícitos, fusión ordenada y
12 GiB de VRAM reservada. Ajuste del ridge, hashes y análisis se ejecutan en CPU. La ejecución
completa —preregistro, piloto, freeze del controlador, cuatro shards, análisis y freeze final— es:

```bash
bash scripts/run_canonical.sh
```

El script exporta los `src/` de las fases heredadas en `PYTHONPATH`; no instala ni modifica Phase 4
o 4.5. Cada etapa también puede reanudarse mediante
`python -m neurodev_phase46.cli.main --help`.
