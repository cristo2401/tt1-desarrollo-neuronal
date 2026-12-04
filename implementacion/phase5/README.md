# Phase 5 — anatomía modular heterogénea y routing condicional

Phase 5 quedó implementada, entrenada y congelada. La fundación CPU/read-only se conserva como
capa de seguridad, y la campaña aprendida añade selección causal de módulos, routing contextual,
evolución EVO-only, 114 vidas/transferencias canónicas y continual learning train-only sobre
CIFAR-10/100.

## Estado

- Entrada histórica: `G3_IMPLEMENTATION_READY_EXPERIMENTAL_PENDING`.
- Checkpoint entrenado: `P5_ANATOMICAL_DIVERGENCE_PASSED`.
- Freeze final: `b7fe4470fc8ccc6be250ad5647310e865a908f5d141ee518adcfa0ecf5ec491e`.
- GenomeSchema v2 append-only: 64 genes P4 intactos + 8 modulares + 8 de routing.
- DAG con firmas tipadas, adapters explícitos y control de ciclos.
- Gramática prefabricada: MLP, Conv1D/2D, Residual, GRULite, StateCell, AttentionLite,
  LayerNorm, GroupNorm y adapters.
- Ramas/fusiones con inicialización preservadora.
- Routing batch-level all-active, soft y hard top-k con presupuesto.
- Hard routing omite realmente el forward de ramas inactivas.
- Estado temporal efímero con políticas de reset y exclusión del checkpoint.
- Trial modules, acciones heterogéneas y planificador auditable.
- StructuralNeedSuite: local, temporal, distante, global y mixed identity-blind.
- Protocolos CL separados: task-incremental, class-incremental y boundary-aware.
- Controles EWC, Progressive task-aware y `DEN_ADAPTED` claramente no exacto.
- Métricas morfológicas, routing, especialización y continual learning.
- CIFAR-10 y CIFAR-100 entrenados solo con sus archivos oficiales de train; test oficial no usado.

## Evidencia principal

- Razón de distancia morfológica entre/dentro de historia: `2.690` (gate `>=1.5`).
- Anatomías: local Conv-heavy, temporal GRU-heavy y relacional Attention-heavy.
- Familias causalmente útiles: Conv1D, GRULite y AttentionLite.
- Hard contextual: `94.15%`; all-active `96.10%`; random `75.45%`; cómputo activo de expertos
  `26.01%`.
- Anatomías con pesos reinicializados: matched−crossed `+0.0423` AUC.
- CIFAR-10 P5−StaticReplay: `+0.0310` (CI cruza cero).
- CIFAR-100 P5−StaticReplay: `−0.0284` (resultado negativo replicado).
- El genoma evolved no superó al neutral en accuracy estructural; se reporta sin ocultarlo.

Informe: `artifacts/learned_campaign/canonical/analysis/SCIENTIFIC_REPORT.md`.
Figura: `artifacts/learned_campaign/canonical/analysis/phase5_results.png`.
Freeze: `artifacts/learned_campaign/canonical/analysis/final_freeze.json`.

## Estructura

```text
src/neurodev_phase5/
├── modules/        # contratos, registry, bloques y adapters
├── graph/          # DAG, ejecutor, route groups y fusiones
├── routing/        # routers, top-k, regularización y diagnóstico
├── development/    # acciones, ramas, trials e historia
├── genome/         # schema v2, decoder y mutación
├── continual/      # protocolos y baselines controlados
├── tasks/          # StructuralNeedSuite, CIFAR y particiones
├── metrics/        # morfología, routing, CL y especialización
├── checkpoint/     # reanudación de anatomía/router/schedulers
├── observability/  # eventos append-only
├── visualization/  # builders de anatomía y heatmaps
└── cli/            # validadores seguros
```

## Verificación

```bash
cd implementacion/phase5
./scripts/verify_phase5.sh
```

El script oculta CUDA para verificar que la fundación siga siendo read-only, ejecuta Ruff, mypy,
54 tests y ambos validadores. La evidencia aprendida se verifica separadamente mediante el freeze
prerregistrado y los hashes canónicos; no se debe reabrir ni sobrescribir esa campaña.
