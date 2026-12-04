# GALAXY.5.0 — Organismo persistente, piloto

**Completado:** [resultados y límites](RESULTS.md). Se cumple el criterio principal de conservación con adquisición acotada: +6,55 pp de retención frente a desarrollo sin protección, IC95% [5,33; 7,86]. No cierra GALAXY.5 completa. [Siguiente paso propuesto, todavía no ejecutado](NEXT_STEPS.md).

Implementación del [plan de GALAXY.5](../PLAN.md). El [protocolo](PROTOCOL.md) se fija antes de ciencia; resultados y análisis exploratorios se publican por separado. No modifica ni reemplaza las conclusiones de GALAXY.4.6-R3.

## Qué ejecuta

32 contextos nuevos, cinco políticas, tres tareas por organismo y tres recorridos: aprendizaje secuencial, inferencia congelada y reaprendizaje. Contrasta crecimiento con primitivas, replay acotado, aislamiento y redes fijas. Tiene cabezas/rutas por tarea, estado episódico explícito, gates neutrales, presupuesto estructural, poda por ablación y archivo reactivable.

Es un piloto **task-aware** con fábrica fija y selección por ensayo corto. No entrena todavía un controlador RL ni el genoma. R3 no se aplica a anatomías para las que no fue calibrado. Tampoco se demuestra ahorro computacional por gates cerrados: las ramas cerradas se calculan para permitir gradientes y calentamiento privado del estado. Esas limitaciones están registradas, no ocultas detrás del término routing.

## Entorno y ejecución recuperable

Se utiliza el entorno Mamba existente `ml-repro-pytorch`; no se instalan paquetes ni se inicia vLLM.

```bash
source implementacion/phase5_GALAXY/galaxy_5/galaxy_5_0/env.sh
python -m galaxy50.isolation run
```

La misma orden reanuda segmentos incompletos y omite resultados completos. Cada segmento guarda estructura, pesos, optimizer, RNG y posición de datos cada 16 actualizaciones. Un corte de energía puede perder hasta 15 actualizaciones del segmento activo; un banco de candidatos incompleto se reconstruye determinísticamente. No borrar `artifacts` para continuar. El límite de sesión es de dos horas y un límite de recursos detiene la ejecución con checkpoints conservados.

Si `artifacts/complete.json` ya existe, la tanda terminó: no relanzar el worker. Los registros son inmutables y no se sobrescriben para repetir una campaña completa.

Sólo después de completar la ciencia:

```bash
python -m galaxy50.audit
```

El auditor sella todos los artefactos científicos antes de abrir paneles externos. No ejecutar entrenamiento sobre un sello ya auditado. No editar código/protocolo congelados: cualquier cambio científico exige revisión nueva.

## Verificación

- `technical_artifacts/tests_cpu.xml`: regresión en proceso sin CUDA visible.
- `technical_artifacts/tests_cuda.xml`: reanudación exacta CUDA en proceso separado.
- `technical_artifacts/benchmark.json`: elección técnica CPU/GPU.
- `technical_artifacts/isolation.json`, `sandbox_smoke.json`, `integration.json`, `grid_integration.json`, `audit_smoke.json`: aislamiento y pruebas completas con namespaces técnicos excluidos de ciencia.
- `technical_artifacts/historical_before.json` y `historical_after.json`: integridad de los manifiestos históricos.
- `artifacts/freeze.json`: fuentes/dependencias/protocolo congelados.
- `artifacts/complete.json`: sólo existe al finalizar todos los contextos calificados.
- `auditor_artifacts/decision_seal.json` y `summary.json`: sello previo a evaluación externa y análisis preregistrado.

El benchmark técnico favoreció CPU (~0,59 s frente a ~0,97 s CUDA por 128 actualizaciones); se usan 12 procesos. Esto no generaliza a redes más grandes: deberá repetirse el benchmark al ampliar anatomías.
