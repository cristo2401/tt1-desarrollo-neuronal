# GALAXY.5.2-R11 · Parada adaptativa de consultas

El ADN desplegado recibe un banco de 64 entradas y una función que devuelve la etiqueta de los índices solicitados. Puede tomar su decisión estructural tras 8, 12 o 16 respuestas. Elige la siguiente consulta con el modelo de R10 y estima el valor de pagar por otro lote de cuatro. El fenotipo puede construir, reutilizar, despertar, archivar o podar con el presupuesto y la memoria del organismo. Se completaron y verificaron el ajuste, la calibración, cinco escenarios externos y el ensayo de novedad con tres ramas. [Resultados](RESULTS.md) · [Protocolo previo](PROTOCOL.md) · [Diagnóstico de novedad](DIAGNOSTIC.md)

## Reproducción en el entorno Mamba del proyecto

Desde la raíz de TT1, el lanzador utiliza el intérprete del entorno `ml-repro-pytorch` y las dependencias históricas de R2 a R10. La campaña registrada utilizó la RTX 5090 para los lectores y los estimadores neuronales y ocho procesos de CPU para los recorridos y verificadores que trabajan con bancos sensoriales. Las versiones de Python, PyTorch y NumPy se guardaron junto con el dispositivo. [Entorno registrado](artifacts/environment.json)

```bash
r11=phase5_GALAXY/galaxy_5/galaxy_5_2_r11
bash "$r11/run.sh" -m pytest -q --disable-warnings -p no:cacheprovider test_r11.py ../galaxy_5_2_r10/test_r10.py ../galaxy_5_2_r9/test_r9.py ../galaxy_5_2_r8/test_r8.py
bash "$r11/run.sh" campaign.py
bash "$r11/run.sh" verify_r11.py
bash "$r11/run.sh" novelty_r11.py
bash "$r11/run.sh" cost_r11.py
bash "$r11/run.sh" figure.py
```

`campaign.py` reanuda desde los checkpoints y verifica las huellas de las fases terminadas. En esta copia ya completa comprueba el sello final y sale. El protocolo, el ajuste, la calibración y los compromisos del organismo tienen huellas separadas. Los conjuntos privados de evaluación se abrieron después de sellar las decisiones. La comprobación de gasto equivalente compara cantidades enteras de etiquetas. [Campaña](campaign.py) · [Registro de la corrección del exportador](REPORTING.md) · Sellos finales (`artifacts/complete.json`, archivo histórico)

## Usar el controlador sobre un recorrido

Este ejemplo funciona con `bash "$r11/run.sh" -` y conserva el organismo entre visitas. La consulta del soporte queda contabilizada por el entorno. La política recibe el método `request`, y devuelve la acción, los índices efectivamente pagados y la secuencia de decisiones provisionales.

```python
from active_r10 import LabelOracle
from arena_r11 import banks_for, environment, roles
from learn_r11 import CORE
from organism import Organism, fit_visit
from stop_r11 import StoppingController
from streams import EVAL_IDS

reader = EVAL_IDS[0]
events = environment(reader, 0, "EVAL", "main", banks_for(reader, roles("A", CORE)))
organism = Organism(2, "dynamic")
controller = StoppingController.load()

for t, visit in enumerate(events):
    encounter = visit.stream
    oracle = LabelOracle(visit.pool_y)
    result = controller.propose(
        organism, t, encounter.task, encounter.memory, visit.pool_x, oracle.request
    )
    assert result.indices == oracle.ordered
    organism.apply(result.action, encounter.task, t)
    fit_visit(organism, encounter)
    print(t, len(result.indices), result.action.op)
organism.check()
```

El argumento opcional `method="fixed8"` ejecuta la comparación de ocho etiquetas con la misma adquisición. `method="selected"`, el valor por defecto de esta API experimental, carga el candidato elegido en calibración. La interfaz admite los dos presupuestos de capacidad de R11, el menú estructural de R9 y el formato de sensores heredado. El modelo de parada usa exclusivamente características públicas hasta la consulta actual. [Interfaz de despliegue](stop_r11.py) · [Decisión sobre el soporte disponible](decision_r11.py)

## Material de evaluación

| Material | Contenido |
|---|---|
| [Ajuste](artifacts/models/training.json) y [calibración](artifacts/selection.json) | Estados docentes, comprobación interna, candidatos y umbrales |
| [Resultados externos y criterios](artifacts/summary.json) | Diez políticas en los recorridos, cinco en los tríos, intervalos por linaje |
| [Auditoría independiente](analysis/verification.json) | Reconstrucción de recibos, pesos, presupuestos, acciones y puntuaciones desde las señales crudas |
| [Diagnóstico de novedad](analysis/novelty.json) | Reconocedor R10 sobre el soporte exacto de R11 y construcción forzada en copias de estados reales |
| [Sensibilidad y tiempos](analysis/costs.json) | Coste de soporte y entrenamiento, sensibilidad al precio y tiempo por decisión en el mismo núcleo de CPU |
| [Figura](analysis/parada_adaptativa.png) | Intervalos de rendimiento y contraste entre reconocer la novedad y construir |
