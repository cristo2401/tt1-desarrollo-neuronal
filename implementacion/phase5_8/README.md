# Phase 5.8 — genoma neural heredable

Estado final: `P58_VALIDATED_NEURAL_GENOME`.

Phase 5.8 reemplaza el genoma escalar falsado en 5.7 por un módulo neural separable. El candidato
seleccionado combina memoria atencional con ocho slots, adaptador low-rank rank 8, bloque residual
gated y cabeza genética. Se entrena con pérdida dual, replay y consolidación diagonal; puede
serializarse, reiniciarse, ablacionarse por componente o implantarse en un cuerpo nuevo.

La campaña realizó 48 vidas de descubrimiento, 108 vidas canónicas, 480 recuperaciones y 1.920
curvas. El genoma seleccionado mejoró adquisición en `+0.01919`, retención en `+0.01067`, recuperación
con el mismo cuerpo en `+0.04545 AUC` y recuperación al trasplantarse a un cuerpo nuevo en
`+0.17741 AUC`. Los intervalos bootstrap preregistrados son positivos. Atención sola fue la mejor
alternativa parsimoniosa; consolidación y entrenamiento dual fueron estadísticamente equivalentes.

## Artefactos principales

- Protocolo: [`docs/PHASE5_8_PROTOCOL.md`](docs/PHASE5_8_PROTOCOL.md)
- Configuración: [`configs/preregistered_phase5_8.json`](configs/preregistered_phase5_8.json)
- Selección congelada: [`artifacts/discovery/selection_freeze.json`](artifacts/discovery/selection_freeze.json)
- Informe científico: [`artifacts/canonical/analysis/SCIENTIFIC_REPORT.md`](artifacts/canonical/analysis/SCIENTIFIC_REPORT.md)
- Resumen numérico: [`artifacts/canonical/analysis/summary.json`](artifacts/canonical/analysis/summary.json)
- Figura: [`artifacts/canonical/analysis/phase5_8_results.png`](artifacts/canonical/analysis/phase5_8_results.png)

## Reproducción

Desde la raíz de `tt1`, usando el entorno existente:

```bash
export PYTHONPATH="$PWD/phase5/src:$PWD/phase5_5/src:$PWD/phase5_8/src"

mamba run -n ml-repro-pytorch python -m neurodev_phase58.cli discover \
  --bank phase5_5/artifacts/discovery/evo.jsonl \
  --controller phase5_5/artifacts/controllers/phenotype_6101.pt \
  --output phase5_8/artifacts/discovery --device cuda

mamba run -n ml-repro-pytorch python -m neurodev_phase58.cli canonical \
  --bank phase5_5/artifacts/discovery/meta.jsonl \
  --controller phase5_5/artifacts/controllers/phenotype_6101.pt \
  --selection phase5_8/artifacts/discovery/selection_freeze.json \
  --output phase5_8/artifacts/canonical --device cuda

mamba run -n ml-repro-pytorch python -m neurodev_phase58.analysis \
  --lifetimes phase5_8/artifacts/canonical/lifetimes \
  --recovery phase5_8/artifacts/canonical/recovery \
  --output phase5_8/artifacts/canonical/analysis
```

Los launchers son reanudables: omiten vidas y recuperaciones que ya tengan artefactos completos.

