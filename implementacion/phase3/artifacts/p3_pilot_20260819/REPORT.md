# Phase 3 — reporte canónico

Cinco semillas por celda del factorial `DEV{0,1} x LEARN{0,1}`.

| Suite | Condición | Validación media | Olvido medio | Creció (de 5) |
|---|---|---:|---:|---:|
| Synthetic | DEV0_LEARN0 | 0.7114 | 0.0721 | 0 |
| Synthetic | DEV0_LEARN1 | 0.7106 | 0.0650 | 0 |
| Synthetic | DEV1_LEARN0 | 0.7134 | 0.0927 | 4 |
| Synthetic | DEV1_LEARN1 | 0.7178 | 0.0616 | 4 |
| FMNIST | DEV0_LEARN0 | 0.1997 | 0.7918 | 0 |
| FMNIST | DEV0_LEARN1 | 0.7894 | 0.1832 | 0 |
| FMNIST | DEV1_LEARN0 | 0.1997 | 0.7918 | 0 |
| FMNIST | DEV1_LEARN1 | 0.7894 | 0.1832 | 0 |

G2 aprobado: **True**.

No se afirma superioridad del desarrollo adaptativo. Sí se observa una reducción grande y repetible del olvido FMNIST por el regulador/replay.
