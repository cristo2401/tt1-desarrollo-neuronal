# Phase 4 — genotipo heredable y evolución poblacional

Esta carpeta contiene la infraestructura y la campaña neuronal canónica de Phase 4. La evolución
se ejecutó sobre Fashion-MNIST 5x2 con separación física `T_EVO/T_META/T_TEST`, 13 campañas y un
recheck meta common-random. El resultado científico pretest es parcial positivo; G3 no se aprueba.

## Estado verificable

- Estado científico: `PARTIAL_POSITIVE`.
- Gate: `G3_NOT_PASSED` por linajes efectivos <2 y cobertura QD=2<3.
- Genoma tipado y versionado de 64 dimensiones.
- Decoder centrado: el vector cero reproduce exactamente los defaults de Phase 3.
- Herencia darwiniana: solo genoma y metadatos de linaje.
- Población 4×4, selección factibilidad/Pareto/rank, un elite por isla.
- Mutación gaussiana por bloques; crossover no existe en la API.
- Migración ring cada cinco generaciones, sin reemplazar el elite.
- Particiones `T_EVO`, `T_META` y `T_TEST`; meta no selecciona y test queda sellado.
- Métricas de diversidad, linajes, QD observacional y evolvabilidad.
- Checkpoint exacto de población, RNG, escenarios, evaluaciones parciales y genealogía.
- MorphoArena individual mínimo, sin oponentes, equipos, comunicación ni self-play.
- 4,953 vidas canónicas incluyendo neutrales, meta, nubes locales y recheck CRN.
- Cero no-finitud y cero violaciones de presupuesto; 100% de vidas factibles.
- Joint: Δ ventaja sobre neutral +0.0203 y Δ mediana +0.0081 (3/3 seeds positivas).
- Máximo joint 268,968 parámetros; 896 crecimientos, 118 intentos de poda, 0 aceptados.
- `T_TEST` permaneció sellado durante evolución, selección y análisis pretest.

## Mapa del código

```text
src/neurodev_phase4/
├── genome/          # representación, schema, decoder, birth y mutación
├── evaluation/      # particiones, CRN, vida neuronal, fitness y test sellado
├── population/      # islas, Pareto/rank y migración
├── evolution/       # loop, campaña, checkpoint, diversidad, QD y evolvabilidad
├── analysis/        # agregación, gate, informe y gráficos
├── lineage/         # genealogía y extinciones
├── observability/   # eventos append-only
├── visualization/   # builders de genealogía, QD y curvas
├── benchmarks/      # toy landscape y MorphoArena individual
└── cli/             # validación, campañas, análisis, freeze y test one-shot
```

## Verificación segura

La fundación y la implementación neuronal se verifican sin actualizar pesos:

```bash
cd implementacion/phase4
./scripts/verify_phase4.sh
./scripts/verify_neural_implementation.sh
```

Comandos individuales:

```bash
CUDA_VISIBLE_DEVICES= mamba run -n ml-repro-pytorch ruff check src tests
CUDA_VISIBLE_DEVICES= PYTHONPATH=../phase1/src:../phase2/src:../phase3/src:src \
  mamba run -n ml-repro-pytorch mypy src
CUDA_VISIBLE_DEVICES= PYTHONPATH=../phase1/src:../phase2/src:../phase3/src:src \
  mamba run -n ml-repro-pytorch pytest -q
CUDA_VISIBLE_DEVICES= PYTHONPATH=../phase1/src:../phase2/src:../phase3/src:src \
  mamba run -n ml-repro-pytorch python -m neurodev_phase4.cli.validate_foundation
```

La configuración neuronal está en `configs/experiments/neural_evolution.yaml`; la preinscripción y
sus enmiendas técnicas están en `docs/NEURAL_EVOLUTION_PROTOCOL.md` y
`docs/PILOT_ADJUSTMENTS.md`. El informe principal está en
`artifacts/neural_campaigns/analysis/SCIENTIFIC_REPORT_PHASE4.md`.

Las afirmaciones permanecen limitadas a tres seeds, vidas comprimidas y Fashion-MNIST. No se
interpreta la ausencia de poda aceptada como éxito y no se cambiaron bins/umbrales después de ver
que el gate falló.
