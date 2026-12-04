# Formalización canónica de Phase 1

## Organismo

Para organismo `i`, generación `k` y paso de vida `t`:

```text
O(i,k,t) = (g, A, Θ, M, D, ρ, H, C)
```

| Símbolo | Contrato |
|---|---|
| `g` | genotipo heredable; en Phase 1 es `NullGenome` |
| `A` | arquitectura tipada y serializable |
| `Θ` | pesos aprendibles |
| `M` | memoria; vacía en Phase 1 |
| `D` | diagnóstico interno; estado inicial constante |
| `ρ` | regulador de aprendizaje; `IdentityRegulator` |
| `H` | historia append-only |
| `C` | consumo y presupuesto computacional |

La arquitectura es `A = (V, E, τV, τE, z)`. En Phase 1 todos los módulos permanecen
`ACTIVE` y el único operador estructural válido es `NOOP`. El fenotipo es
`φ = (A, Θ, M, D, ρ)`.

## Escalas temporales

| Nombre | Significado | Activo en Phase 1 |
|---|---|---|
| `step` (`t`) | actualización de optimización | sí |
| `task` (`j`) | tarea dentro de una vida | sí |
| `life` (`ℓ`) | vida completa | reservado |
| `generation` (`k`) | generación evolutiva | reservado |
| `population/island` (`p`) | agrupación evolutiva | reservado |
| `team/clan` (`c`) | agrupación social | reservado |

Los campos reservados existen en los eventos como valores nulos. No tienen implementación
conductual escondida.

## Señales no intercambiables

```text
loss != score != reward != fitness != external_test_metric
```

Phase 1 solo actualiza pesos mediante `loss` y reporta métricas externas `Q`. Ninguna métrica se
nombra `reward` o `fitness`.

## Invariantes de arquitectura

1. `ArchitectureSpec` es inmutable, serializable y hashable canónicamente.
2. Cada módulo posee identidad estable, padres, hijos y nombres de parámetros.
3. El modelo puede reconstruirse solo desde la especificación.
4. `params_active == params_total` en Phase 1.
5. `OrganismSpec` contiene `NullGenome` e `IdentityRegulator`.
6. El trainer no decide ni propone cambios estructurales.

## Safety Kernel

El kernel externo controla `max_parameters`, `max_vram_bytes`, `max_gpu_seconds`,
`max_wall_seconds`, acciones permitidas, splits y terminación. El organismo, el trainer y una
futura política de desarrollo no pueden modificarlo. El conjunto canónico de acciones es:

```text
allowed_structural_actions = [NOOP]
```

