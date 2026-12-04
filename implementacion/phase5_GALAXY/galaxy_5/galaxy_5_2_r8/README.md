# GALAXY.5.2-R8 · Desarrollo bajo presupuesto

Ocho políticas o condiciones siguen a los mismos organismos por doce encuentros. Se compara la dinámica con bancos fijos que también seleccionan, paginan y reaprovechan ramas. La evaluación usa tres límites de capacidad, dos órdenes, reglas de transferencia reservadas, replay común y lesión seguida de reparación.

[Informe científico](RESULTS.md) · [Protocolo previo](PROTOCOL.md) · [Controlador seleccionado](artifacts/selection.json) · [Resumen pareado](artifacts/summary.json) · [Auditoría independiente](analysis/verification.json)

## Ejecutar y verificar

Desde la raíz de TT1 se usa el entorno Mamba existente `ml-repro-pytorch`. Los lectores y manifiestos de R5, R6 y R7 deben estar disponibles en el workspace original.

```bash
r8=phase5_GALAXY/galaxy_5/galaxy_5_2_r8
bash "$r8/run.sh" -m pytest -q -p no:cacheprovider test_r8.py
bash "$r8/run.sh" run_r8.py
bash "$r8/run.sh" verify_r8.py
bash "$r8/run.sh" diagnose_r8.py
bash "$r8/run.sh" structure_r8.py
bash "$r8/run.sh" details.py
bash "$r8/run.sh" figure.py
```

El ejecutor de entrega verifica la campaña ya completada. Ante una interrupción recupera el controlador sellado y las trayectorias publicadas atómicamente. Antes de completar ese sello puede reconstruir como máximo el bloque de trabajo pendiente de cada proceso. El ajuste docente se guarda por linaje y los recorridos externos por linaje, orden y presupuesto. Los archivos de ajuste y calibración preceden al sello del controlador. Los estados de todos los pasos y gemelos de reparación preceden a la puntuación externa. La especificación original del cálculo está en `campaign_r8.py` y el punto de entrada reproducible es `run_r8.py`. [Historial de la corrección de exportación](SERIALIZATION.md)

## Consultar un organismo con observaciones crudas

La función `live_r8.load` restaura un linaje, método y presupuesto concretos. Los pesos del núcleo compartido de GRID y SET se cuentan una sola vez. `predict` recibe tres lotes de subepisodios y el identificador de contexto observable. Cada lote incluye escritura, distractor y consulta. La respuesta continua se convierte en clase comprobando si es positiva.

```python
from live_r8 import load, predict

readers, state = load("R6_new_00", order=0, capacity=2, method="dynamic", device="cuda")
# grid_a y grid_b tienen forma [N, 3, 8, 49]. set_a tiene forma [N, 3, 8, 48].
score = predict(readers, state, context_id, [("G", grid_a), ("S", set_a), ("G", grid_b)])
prediction = score > 0
```

El generador de R8 indica si el contexto concreto pide tres subepisodios GRID, tres SET o la secuencia mixta GRID–SET–GRID. El lector crudo acepta los lotes en el mismo dispositivo que sus pesos. La auditoría proporciona un ejemplo ejecutable para los seis contextos de cada uno de los 24 linajes. [Entrada cruda](live_r8.py) · [Repetición y comparación con caché](verify_r8.py)

## Archivos de investigación

- Gemelos de entrenamiento (`artifacts/twins`, archivo histórico), calibración (`artifacts/cal`, archivo histórico) y sello del controlador (`artifacts/controller_seal.json`, archivo histórico).
- Estados, acciones y reparación por trayectoria (`artifacts/external_traces`, archivo histórico), sello anterior a evaluación (`artifacts/decisions_seal.json`, archivo histórico), puntuaciones por encuentro (`artifacts/scores`, archivo histórico) y sello final (`artifacts/complete.json`, archivo histórico).
- [Transferencia por familia y retención temporal](analysis/details.json), [diagnóstico de acciones disponibles](analysis/diagnostic/summary.json) e [intervenciones sobre crecimiento y poda](analysis/structure/summary.json).

Los intervalos primarios se agrupan por linaje. Los dos análisis de decisiones individuales son exploratorios y tienen sus propios protocolos y artefactos. Los presupuestos se aplican a la anatomía examinada. La política, las rutas y el replay se contabilizan aparte en el informe.
