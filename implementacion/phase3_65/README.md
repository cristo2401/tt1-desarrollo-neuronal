# Phase 3.65 — transferencia entre familias heterogéneas

Experimento exploratorio, posterior a Phase 3.6. Un mismo organismo recibe sucesivamente texto,
series temporales, visión desequilibrada y visión natural difícil. Cada familia tiene dimensiones de
entrada y salida distintas, por lo que se usan adaptadores y cabezas explícitas por familia; el
tronco y las ramas estructurales sí se comparten.

Esta prueba mide transferencia, interferencia, crecimiento y reaprendizaje. **No demuestra routing
autónomo**: durante entrenamiento e inferencia se entrega el identificador de familia. El protocolo
pretest completo está en `docs/PROTOCOL.md`.

La campaña canónica y su interpretación conjunta con Phase 3.6 están cerradas en
`docs/SCIENTIFIC_REPORT_PHASE36_365.md`.

Las fuentes preparadas de Phase 3.5 se reutilizan sin duplicar datos. La campaña se ejecuta dentro de
`ml-repro-pytorch`; los artefactos pilotos y canónicos se mantienen separados.
