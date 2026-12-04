# GALAXY.4 Estado de implementación

23 de octubre de 2026. Estado de campaña: **STOPPED_AT_BRIDGE_GATE**. El usuario autorizó implementación, pero el protocolo exige detener el escalamiento si falla el puente. No hay proceso esperando entrenamiento ni autorización pendiente sobre vLLM.

| Componente del plan | Estado actual |
| --- | --- |
| Entorno Mamba, imports de núcleo certificado y fuentes históricas | Reutilizados sin edición |
| Carrier con P establecida y sitio Q independiente | Implementado y probado en CPU/CUDA |
| Contrato básico PatchProposal, edición tipada y límites | Implementado; no constituye un ADN aprendido |
| Neutralidad, rollback en clones y reanudación | Pruebas aprobadas; no hay servicio de commit autónomo |
| Catálogo nuevo de 36 bloques | Preparado sin etiquetas de calidad |
| Búsqueda uniforme, caminata y MAP con ledger | Piloto ejecutado, replay exacto |
| Controles estáticos y transferencia | 96 contextos completos, 1248 brazos |
| Observaciones predecisión del receptor | Extractor implementado y probado; no usado para ajustar un selector |
| Ampliación a los otros 24 bloques | No ejecutada por gate negativo |
| Genoma lento estimado para entrenamiento del ADN | Pendiente |
| Constructor neuronal supervisado | No implementado ni entrenado; condicionado al puente |
| Ajuste contextual por recompensa y control supervisado adicional | No ejecutado |
| Tres corridas de conservación y reaprendizaje | Pendientes de su etapa; no realizadas en este piloto |
| Calibración y confirmación reservada | Cerradas |
| GALAXY.4.5 | No abierta |
| GALAXY.5 | Fuera de alcance por instrucción del usuario |

El [informe](./RESULTS.md) explica la evidencia positiva de las piezas y la falta de margen suficiente frente al control de descubrimiento. Los resultados no se sustituyen por una variante más favorable. Cualquier nueva pregunta necesita protocolo y procedencia separados, sin modificar el freeze del piloto.

## Operación

Desde el directorio raíz del proyecto:

```bash
bash phase5_GALAXY/galaxy_4/check.sh
bash phase5_GALAXY/galaxy_4/run.sh verify
bash phase5_GALAXY/galaxy_4/run.sh status
```

`check.sh` usa CPU y omite las dos pruebas nuevas CUDA; la entrega final ejecutó también CUDA y las regresiones heredadas. Los comandos `prepare`, `freeze` y `pilot` conservan identidades y resultados existentes. No se debe repetir `benchmark` sobre sus artefactos terminados para interpretar sus tiempos de caché como entrenamiento nuevo.

`development` comprueba primero el gate de piloto y se niega a continuar con el resultado actual. No hay comandos de aprendizaje o reserva que eludan esa restricción. Una interrupción antes de terminar un brazo conserva checkpoint cada 16 pasos; los resultados ya completados se reutilizan sin reemplazar semillas. No se instaló automatización ni autoarranque.
