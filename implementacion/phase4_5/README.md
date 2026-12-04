# Phase 4.5 — auditoría causal del genoma

Phase 4.5 no modifica ni reabre Phase 4. Usa sus snapshots congelados como tratamientos y separa
genética de desarrollo, regulación de aprendizaje, crecimiento, capacidad estática y transferencia.

## Estado final

- Campaña: 300 vidas canónicas, 120 Fashion y 180 de transferencia.
- Integridad: 300/300 factibles, cero no-finitud, cero violaciones y un rollback seguro.
- Gate diagnóstico: `P4_5_PASSED`.
- Estado científico: `PARTIAL_POSITIVE_STRONG_IN_DOMAIN_MECHANISM`.
- Evidencia fuerte: crecimiento dinámico sobre no-growth y red estática pareada en Fashion.
- Evidencia negativa útil: transferencia estructural mixta; sobrecrecimiento en K49/CIFAR;
  `g_learn` aislado sin ventaja general; poda real todavía no resuelta.

El protocolo pretest está en `docs/PROTOCOL.md`; la configuración canónica en
`configs/canonical.yaml`. Los artefactos se escribirán bajo `artifacts/canonical/` con hashes de
procedencia, resultados por vida, análisis pareado, figuras y un informe científico.

El veredicto interpretativo está en `artifacts/canonical/analysis/FINAL_INTERPRETATION.md`; el
informe generado y todas las cifras en `artifacts/canonical/analysis/SCIENTIFIC_REPORT.md` y
`aggregate.json`.

## Ejecución

```bash
cd implementacion/phase4_5
./scripts/verify.sh
./scripts/run_canonical.sh
```

Se usa el entorno Mamba `ml-repro-pytorch` y `PYTHONPATH` explícito hacia las fases anteriores.
