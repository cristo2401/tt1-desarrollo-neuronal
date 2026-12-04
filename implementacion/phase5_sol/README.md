# Phase 5-SOL — Sustrato Organísmico Latente

**Primitivas tipadas, compatibilidad, reciclaje representacional acotado y memoria de
variaciones.**

Estado: `TECHNICAL_DISCOVERY_EXECUTED_NOT_CONFIRMATORY`.

Phase 5-SOL es una fase nueva, no una condición adicional de Phase 5.89. Ya existen dos arenas
procedurales, un organismo P/C/A/K, una cronología experimental V8→V12 y un motor transaccional de
slots.
Nada de ello es todavía evidencia confirmatoria: las particiones retenidas de ambas arenas se han
consultado durante el desarrollo, los controles actuales no están igualados en cómputo de
entrenamiento y no existe una suite externa preregistrada.

## Estado verificable

| Elemento | Estado actual | Qué permite afirmar |
|---|---|---|
| `PrimitiveArena` algebraica | Implementada; train, held composition y held depth ya abiertos | Funcionamiento y diagnóstico de desarrollo |
| `ModalPrimitiveArena` | Implementada; GRID/SEQUENCE/SET y A→B→C→A ya abiertos | Funcionamiento, interferencia y retorno en desarrollo |
| V8 `TRI_AUX_POSITIONAL_RECYCLER_V8` | Piloto técnico observado, una seed | Activó rutas C/A; no superioridad |
| V9 `ADAPTIVE_BOUNDED_RECYCLER_V9` | Piloto técnico observado, una seed | El gate ejecuta; no ventaja consistente de T2 |
| V10 `COORDINATE_CAUSAL_RECYCLER_V10` | Piloto técnico observado, una seed | Corrige coordenadas y causalidad temporal |
| V11 `RESIDUAL_CORRECTION_RECYCLER_V11` | Intermedio observado, una seed | Introdujo corrección residual; aislamiento aún incompleto |
| V12 `CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12` | Discovery canónico, 6 seeds pareadas | Señal positiva de C en composición; T2 no superior consistente |
| Memoria residual EMA `K=8` | Integrada, pero con cero escrituras y cero ocupación en los pilotos registrados | Seguridad de inferencia; no utilidad de memoria |
| `FixedSlotBank` + transacciones | Implementado y probado de forma aislada | Corrección unitaria del motor; no plasticidad del organismo |
| Controles estáticos R2 | Param-match 0,145%; compute-match 2,171%; 6 seeds cada uno | Válidos por recurso separado, retrospectivos; no match conjunto |
| Confirmación | `NOT_PREREGISTERED`; suite externa sellada/no accedida | Ningún `VALIDATED` ni `SOL_GO` |

Las revisiones V1–V11 son trazas de iteración arquitectónica y no deben agregarse con las seis seeds
V12 para aumentar `n`. Todos los artefactos conservan el rol `TECHNICAL_DISCOVERY_ONLY`.

## Arquitectura implementada

```text
entrada + InterfaceSpec
   ├── P: fenotipo rápido ───────────────────────────┐
   └── C: patrón sensible a geometría ───────────────┤
                                                      ▼
                                  banco de primitivas tipadas
                                                      │
                         A: atención con coords + máscara causal
                         banco P/C detached; iteración 1 siempre activa
                         iteración 2 acotada por gate V9+
                                                      │
                         K: memoria residual EMA (K=8)
                                                      │
                         corrección residual V12 sobre base P+C limpia
```

Desde V9 no existe un bucle libre ni ahorro dinámico de MACs. `SOL_FULL_T2` calcula como máximo dos
iteraciones con pesos compartidos: la primera siempre se aplica y, tras ella, un controlador usa el
error de predicción RMS y el tamaño RMS del paso candidato para escalar suavemente la segunda.
V10 añadió coordenadas normalizadas/canónicas y bloqueó futuras keys en SEQUENCE. V12 entrega a A
valores P/C detached, define una base P+C que excluye A y memoria, y suma una corrección de logits
residual, bias-free y regularizada (`aux=0.25`, L2 desplegado `=0.01`).
`SOL_T1` ejecuta una sola iteración y por tanto **no** es equal-MAC. La condición
`SOL_NO_PATTERN_SHAM` sí ejecuta el forward de la rama C, pero lo hace sin backward equivalente y
descarta sus tokens; tampoco es un control de recursos válido.

## Las dos arenas

### Arena algebraica

`PrimitiveArena` codifica datos e instrucciones explícitas del programa —no un ID opaco— para
programas escalares y vectoriales con `ADD`, `MULTIPLY`, `SIGMOID`, `TANH` y composiciones. Sus
particiones son por grafo completo:

- `train_discovery`: 10 programas;
- `held_out_composition`: 6 programas;
- `held_out_depth`: 4 programas.

La configuración por defecto produce 640 ejemplos balanceados y registra specs, blueprints, hashes
y auditoría de solapamiento cero entre grafos. Los dos held-outs son ahora desarrollo contaminado.

### Arena modal

`ModalPrimitiveArena` contiene tres familias contrabalanceadas:

- relación entre motivos locales en grids (`GRID`, forma `[2, 12, 12]`);
- orden/conjunción temporal diferida (`SEQUENCE`, forma `[32, 3]`);
- binding distante con distractores incompatibles (`SET`, forma `[16, 6]`).

Cada familia tiene 4 plantillas de discovery, 3 de composición retenida y 2 de profundidad
retenida. La configuración por defecto produce 864 ejemplos balanceados, con pares construidos para
evitar que media o norma marginal resuelvan el label. El schedule continuo es A→B→C→A. Sus held-outs
también han sido observados durante el desarrollo y no son confirmatorios.

## Resultado técnico V12

La campaña canónica V12 usó seis seeds pareadas (50901–50906) en las arenas ya contaminadas. Frente
al sham sin patrón, Full mostró señal positiva en composición algebraica (AUC medio +0.01443,
IC bootstrap descriptivo 95% [0.00597, 0.02463]) y en los held-outs modales A inicial/retorno. La
profundidad algebraica fue inconclusa. Las sondas within-checkpoint también encontraron contribución
positiva de patrón en grid-composition y temporal-depth.

Eso es evidencia interna útil de que C ya no es sólo una ruta inerte, pero no es confirmación: el
sham no iguala backward y los held-outs guiaron V1–V12. A su vez, Full T2 fue levemente peor que T1
en AUC de composición algebraica (−0.000868; IC [−0.001736, −0.000217]) y el resto fue cercano a cero
o mixto. No hay base para afirmar superioridad del reciclaje adaptativo T2. Retención/recovery en
train saturaron a 1.0 y no son informativos.

La enmienda de recursos R2 añadió width 120 sin mirar performance y permitió comparar seis reruns
SOL byte-exactos con dos estáticos. SOL mejoró endpoint de composición frente a param-match
(+0.00868; IC [0.00174, 0.01563]) y compute-match (+0.01736; IC [0.00694, 0.02865]), pero perdió
consistentemente endpoint de profundidad (−0.03255 y −0.02344, respectivamente). En AUC, la
composición fue compatible con cero y la profundidad fue peor que param-match; además SOL fue mucho
peor que compute-match en train AUC. Conclusión: señal composicional específica, no superioridad
global frente a estáticos.

![Resumen descriptivo de controles V12](artifacts/resource_controls_v12/resource_controls_summary.png)

Los artefactos V8–V12 muestran ejecuciones finitas, evaluaciones congeladas sin cambios de hash y
cero acceso a datos externos o tests históricos. Aun así, los contrastes no son confirmatorios
porque:

- Full y T1 no tienen el mismo cómputo de entrenamiento;
- el sham de patrón no iguala backward;
- la memoria EMA no escribió;
- el banco estructural no está conectado;
- R2 sólo iguala parámetros y cómputo en controles distintos, no conjuntamente;
- las particiones retenidas guiaron iteraciones V1–V12.

Por eso, incluso resultados favorables sólo motivan la siguiente iteración de discovery.

## Contratos vigentes

- máximo de reciclajes fijo; nunca `while` libre;
- evaluación congelada sin escritura de memoria ni cambio de hashes;
- ninguna identidad de dataset entra al recycler ni al controlador de continuación;
- cabezas, fenotipo, optimizador, replay y estado temporal nunca se heredan;
- parámetros, parámetros-paso, MACs forward/backward, tiempo y memoria se reportan por condición;
- un control fuera de tolerancia se declara inválido;
- `FixedSlotBank` permanece fuera del organismo hasta una integración y prueba causal separadas;
- discovery no autoriza afirmaciones científicas.

## Documentos y artefactos

- [Contrato arquitectónico](docs/ARCHITECTURE.md)
- [Protocolo y registro de estado](docs/PROTOCOL.md)
- [Informe de discovery V12](docs/DISCOVERY_REPORT.md)
- [Amenazas a la validez](docs/THREATS_TO_VALIDITY.md)
- [Configuración de discovery](configs/discovery.json)
- [Plantilla confirmatoria no preregistrada](configs/confirmatory_template.json)
- Pilotos V8: `artifacts/tri_aux_recycler_v8/`
- Pilotos V9: `artifacts/v9_gate_pilot/`
- Pilotos V10/V11/V12: `artifacts/v10_gate_pilot/`, `artifacts/v11_gate_pilot/` y
  `artifacts/v12_gate_pilot/`
- Campaña canónica V12: `artifacts/canonical_v12/`
- Matching de una revisión previa: `artifacts/discovery/resource_match.json`
- Freeze retrospectivo R2: `configs/resource_grid_v12_r2.json`
- Ejecución y análisis R2: `artifacts/resource_controls_v12/`

## Verificación local sin campaña

El entorno de autoridad es Mamba `ml-repro-pytorch`:

```bash
cd implementacion/phase5_sol
mamba run -n ml-repro-pytorch env PYTHONPATH=src pytest -q
mamba run -n ml-repro-pytorch ruff check src tests
mamba run -n ml-repro-pytorch mypy --strict src
```

Estas órdenes verifican código; no convierten los pilotos en evidencia confirmatoria ni autorizan
crear/abrir una suite confirmatoria.
