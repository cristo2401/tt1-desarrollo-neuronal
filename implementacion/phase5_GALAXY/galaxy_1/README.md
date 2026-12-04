# Phase 5-GALAXY.1 — Lenguaje neuronal tipado y acotado

## GALAXY.1-R2: sustrato físico certificado

R2 es la implementación canónica nueva. Se construyó en el namespace
`neurodev_galaxy1.r2` y preserva GALAXY.1 v1 como evidencia retrospectiva inmutable. R2 no busca
ni entrena programas: establece la física computacional que un generador futuro podrá utilizar
sin saltarse tipos, presupuestos, causalidad, estado o transacciones.

Incluye:

- IR físico versionado sin operaciones finales como convolución, atención, residual o LSTM;
- expansión higiénica de macros, typechecker y análisis explícito de efectos;
- canonicalización determinista con certificado reproducible;
- intérprete normativo y backend independiente basado en `torch.fx`;
- contabilidad estática de parámetros, bytes, estado, activaciones y MAC;
- igualdad acotada mediante un e-graph tipado sólo para reglas exactas y regiones puras;
- implantación `DORMANT/SHADOW/ACTIVE`, morfismos funcionales y rollback double-buffer;
- checkpoint integral, atómico, hasheado y de restauración exacta;
- programas humanos de expresividad fuera del paquete y físicamente invisibles al buscador.

La arquitectura, el protocolo y las amenazas están en
[`docs/R2_ARCHITECTURE.md`](docs/R2_ARCHITECTURE.md),
[`docs/R2_PROTOCOL.md`](docs/R2_PROTOCOL.md) y
[`docs/R2_THREATS_TO_VALIDITY.md`](docs/R2_THREATS_TO_VALIDITY.md).

La certificación R2 requiere un ACK explícito y no autoriza entrenamiento:

```bash
cd implementacion/phase5_GALAXY/galaxy_1
GALAXY1_R2_ACK=TECHNICAL_CERTIFICATION_NO_TRAINING ./scripts/run_r2_certification.sh
```

## GALAXY.1 v1 (retrospectivo)

GALAXY.1 transforma la biblioteca intermedia de SOL.1 en programas construidos desde primitivas
más fundamentales. No existe una operación llamada `CONV`, `ATTENTION`, `RESNET` o `LSTM` en el
lenguaje. Esas estructuras se expresan combinando:

- proyección, normalización y activaciones;
- suma, multiplicación y complemento `1−x`;
- desplazamientos causales o espaciales;
- compatibilidad QK, máscara explícita, softmax y agregación;
- un combinador causal `SCAN` cuya celda también es un grafo algebraico tipado.

El compilador rechaza antes de crear parámetros cualquier grafo con tipos, causalidad, geometría,
profundidad, número de nodos, atención o parámetros fuera del contrato. La salida externa siempre
es `[B,8,48]` y la implantación sigue siendo residual/neutral mediante una ganancia separada.

## Qué valida esta fase

1. seis programas de referencia recompuestos desde las primitivas;
2. matching de parámetros ≤1% respecto de los skills nativos de SOL.1;
3. 1.000 programas generados por layout sin violar presupuestos;
4. comparación pareada `NOOP / NATIVE_SOL / GALAXY_PROGRAM / SHUFFLED_PROGRAM`;
5. ocho semillas y siete benchmarks mecanísticos.

GALAXY.1 no aprende aún a generar programas. Ese generador pertenece a GALAXY.2 y sólo queda
autorizado si el lenguaje supera sus gates técnicos y funcionales.

## Ejecución

```bash
cd implementacion/phase5_GALAXY/galaxy_1
PHASE5_GALAXY1_ACK=RETROSPECTIVE_DISCOVERY ./scripts/run_discovery.sh
```
