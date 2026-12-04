# Phase 4.7 — control estructural no lineal y consciente del coste

Phase 4.7 corrige los mecanismos que limitaron Phase 4.6 antes de introducir routing heterogéneo en
Phase 5. Usa un ensemble Extra-Trees por acción, incertidumbre conservadora, reward multi-horizonte,
contexto de complejidad y redundancia funcional de ramas.

No modifica Phase 4–4.6 ni abre tests oficiales. El diseño completo está en
[`docs/PROTOCOL.md`](docs/PROTOCOL.md) y todos los seeds/umbrales en
[`configs/canonical.yaml`](configs/canonical.yaml).

La campaña usa el entorno Mamba `ml-repro-pytorch` y ocho workers GPU:

```bash
bash scripts/run_canonical.sh
```

El script congela preregistro y controlador antes de abrir la evaluación confirmatoria.
