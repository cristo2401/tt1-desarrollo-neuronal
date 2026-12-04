# Phase 3.5 — crecimiento causal bajo capacidad limitada

Phase 3.5 responde la limitación principal de Phase 3: el organismo FMNIST tenía capacidad ociosa y
no necesitó crecer. Aquí nace deliberadamente pequeño sobre CIFAR-10 y se compara con controles
pareados por tamaño, cómputo y calendario antes de habilitar evolución neuronal en Phase 4.

La extensión multidominio ya está completa. Añade texto (20 Newsgroups), señales temporales
(UCI HAR), datos severamente desequilibrados (K49 long-tail 100:1), visión difícil (CIFAR-100) y
aprendizaje por refuerzo (CartPole y Acrobot). Son 150 vidas canónicas adicionales: seis escenarios,
cinco condiciones y cinco semillas.

La campaña canónica terminó el 20 de agosto de 2026: cinco semillas por cinco condiciones, 12.000
pasos por vida y apertura única del test después de congelar validation. El gate técnico está
aprobado. El resultado científico es positivo pero acotado: el diagnóstico mejora el endpoint frente
al mismo calendario de crecimientos desplazado, aunque aprende más lento y no demuestra ventaja
frente a un modelo estático igualado por cómputo.

Resultados principales en test:

| Condición | Accuracy | Diferencia de ADAPTIVE |
|---|---:|---:|
| `ADAPTIVE` | 49,62% | — |
| `STATIC_SMALL` | 43,42% | +6,20 pp, IC95% positivo |
| `STATIC_FINAL` | 52,06% | −2,44 pp |
| `STATIC_COMPUTE` | 49,21% | +0,41 pp, IC95% cruza cero |
| `YOKED_COMPUTE` | 48,31% | +1,31 pp, IC95% positivo |

Documentos y artefactos:

- protocolo preespecificado: [docs/PROTOCOL.md](docs/PROTOCOL.md);
- informe completo: [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md);
- resolución del gate: [docs/G2_5_GATE.md](docs/G2_5_GATE.md);
- análisis de validation: [artifacts/p35_canonical_20260820/REPORT_VALIDATION.md](artifacts/p35_canonical_20260820/REPORT_VALIDATION.md);
- resultado sellado: [artifacts/p35_canonical_20260820/sealed_test_aggregate.json](artifacts/p35_canonical_20260820/sealed_test_aggregate.json).
- protocolo multidominio congelado: [docs/MULTIDOMAIN_PROTOCOL.md](docs/MULTIDOMAIN_PROTOCOL.md);
- informe multidominio final: [docs/MULTIDOMAIN_REPORT.md](docs/MULTIDOMAIN_REPORT.md);
- resultados multidominio: artifacts/multidomain/canonical_20260820 (`artifacts/multidomain/canonical_20260820`, archivo histórico).

El resultado multidominio es positivo pero específico: CIFAR-100 conserva ventaja de endpoint frente
a tamaño, cómputo y timing; K49LT confirma crecimiento útil sin aislar una ventaja de timing; texto y
HAR producen abstención reproducible; CartPole y Acrobot muestran que la política todavía no es
robusta en RL. Los seis tests fueron abiertos una sola vez después de congelar 150 checkpoints.

Entorno requerido: `ml-repro-pytorch`. Los comandos que actualizan pesos exigen `--execute`; el
test quedó bloqueado después de su única apertura. `./scripts/verify_phase35.sh` reproduce las
comprobaciones estáticas y CPU sin entrenar ni acceder a datos sellados.
