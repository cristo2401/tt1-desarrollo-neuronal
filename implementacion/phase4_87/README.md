# Phase 4.87 — Transferencia estable y destilación RL multiexperto

Phase 4.87 exige estabilidad entre generaciones. Sólo conserva el controlador 4.8 para KMNIST,
donde la mejora frente a 4.75 se repitió en 4.85 y 4.86. En Fashion revierte a 4.75 porque la
ventaja 4.85 no replicó. MNIST prueba una transferencia de 4.8 observada una vez y CIFAR10
`train-only` es la familia cero-shot nueva.

La ruta 4.75 incorpora una guardia de soporte anterior al modelo: fuera de soporte devuelve
`NOOP` sin hacer una predicción extrapolada y audita el fallback. En paralelo se entrena un FQI
destilado con las trayectorias congeladas del mejor experto por familia de 4.86.

La campaña usa 12 semillas nuevas, tres genomas fuente, ocho familias y diez condiciones. No
usa tests oficiales ni splits llamados validation.
