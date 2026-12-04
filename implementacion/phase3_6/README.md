# Phase 3.6 — memoria y reaprendizaje bajo plasticidad estructural

Esta fase prueba un mismo organismo a través de secuencias de tareas compatibles. Separa tres
pasadas: adquisición secuencial, inferencia congelada y reaprendizaje desde el checkpoint final.

No mezcla entradas incompatibles; esa muestra exploratoria vive en `../phase3_65`. Los comandos que
actualizan pesos requieren `--execute`. El holdout de la segunda pasada sólo puede abrirse después de
congelar la campaña canónica y queda bloqueado tras una apertura.

El diseño científico completo está en [docs/PROTOCOL.md](docs/PROTOCOL.md).
