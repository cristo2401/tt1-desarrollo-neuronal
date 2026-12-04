# Alineación con los dos documentos de investigación

Se revisaron completas las 21 páginas de la investigación integral v2 y las 32 páginas de la
propuesta de memoria. La implementación adopta el corte conservador acordado posteriormente:

| Decisión | Phase 1 | Phase 2 |
|---|---|---|
| Track individual | `A0`: red fija + logging | `A1`: grow/prune manual |
| Track de sistemas | `S0`: IDs, eventos, checkpoints | `S1/S3`: optimizer migration + shadow/rollback |
| Acción estructural | únicamente `NOOP` | `WIDEN` y `PRUNE` seguros; `ADD_BLOCK` después |
| Arquitecturas | MLP small/large como controles | CNN semilla como puente estructural |
| Dataset | Fashion-MNIST standard + Split 5×2 | los mismos datos; ninguna nueva familia todavía |
| Evolución/genotipo | contrato reservado | fuera de Phase 2; corresponde a `A3` |

## Mejoras incorporadas a Phase 1

1. Se añadió la CNN semilla exacta del roadmap: Conv 3×3/32, Conv 3×3/64, pooling y MLP 128.
2. Se mantuvieron los MLP porque son mejores controles para separar capacidad de adaptación.
3. Se descargó el Fashion-MNIST completo y se auditaron checksums, tamaños y balance por clase.
4. Se verificó inferencia CPU sin entrenamiento para los tres modelos.
5. La matriz bibliográfica ahora identifica las referencias exactas de Meta-Learning an Evolvable
   Developmental Encoding, Plasticity of Growing and Elastic Neural Networks, Network Morphism y
   GradMax.

## Invariantes derivados de los PDF

- Introducir una escala por vez y mantener las demás congeladas.
- Toda transformación estructural crea candidato, mide shock, valida en sombra y hace commit o
  rollback.
- Los IDs de módulos y parámetros sobreviven a transformaciones.
- El estado AdamW debe migrarse por reglas explícitas; un cambio de forma nunca puede cargarlo a
  ciegas.
- Se reportan igual presupuesto máximo e igual cómputo efectivo.
- El test oficial no decide crecimiento, poda, hiperparámetros ni rollback.
- PyTorch eager es la implementación canónica; `torch.compile` queda fuera mientras cambie la
  topología.

## Límites que evitan adelantar fases

No se implementan todavía controlador de desarrollo, homeostasis aprendida, genotipo, replay,
evolución, población, islas, mentores, routing, RL ni componentes sociales. Esos mecanismos solo
serán defendibles cuando `WIDEN/PRUNE` y la migración de estado pasen el gate técnico.

