# GALAXY.5.2-R13 · Aprender cuándo proteger una rama

R13 entrena al ADN para elegir entre reutilizar una rama, adaptarla protegiendo respuestas anteriores y construir. Cada decisión se evalúa hasta el encuentro doce de la vida del organismo. Un ensayo posterior comprueba qué cambia al comparar cada rama protegida con la misma rama actualizada de forma ordinaria. La ejecución incluye entrenamiento, calibración, evaluación externa, confirmación prospectiva y reconstrucción independiente. [Informe y conclusiones](RESULTS.md) · [Diseño principal](PROTOCOL.md) · [Diseño de la confirmación](CONFIRMACION.md)

## Reproducir en Mamba

Desde la raíz de TT1 se usa el entorno existente `ml-repro-pytorch`. La RTX 5090 ejecutó los lectores sensoriales y el ajuste de los conjuntos de redes neuronales. Los árboles, los recorridos del organismo y la reconstrucción independiente se ejecutaron en CPU con hasta doce procesos. [Entorno registrado](artifacts/environment.json)

```bash
r13=phase5_GALAXY/galaxy_5/galaxy_5_2_r13
bash "$r13/run.sh" -m pytest -q --disable-warnings -p no:cacheprovider test_r13.py ../galaxy_5_2_r12/test_r12.py ../galaxy_5_2_r11/test_r11.py ../galaxy_5_2_r10/test_r10.py ../galaxy_5_2_r9/test_r9.py ../galaxy_5_2_r8/test_r8.py
bash "$r13/run.sh" campaign.py
bash "$r13/run.sh" verify_r13.py
bash "$r13/run.sh" confirm_r13.py
bash "$r13/run.sh" verify_confirm.py
bash "$r13/run.sh" figure.py
```

La campaña verifica las huellas de R12 y ajusta los cuatro controladores de R13. Guarda los estados docentes por linaje y repetición, los recorridos por linaje, panel, repetición, orden y capacidad, y sus evaluaciones por separado. Cada etapa terminada tiene un manifiesto con huellas SHA-256. Al repetir los comandos tras una interrupción se reutilizan los archivos completos. Tras el cierre, los lanzadores verifican los manifiestos. La confirmación tiene su propio directorio y sus semillas. [Campaña](campaign.py) · [Auditoría principal](verify_r13.py) · [Confirmación](confirm_r13.py) · [Auditoría de la confirmación](verify_confirm.py)

## Usar el controlador sobre un recorrido

El ejemplo despliega la lectura emparejada confirmada. El valor predeterminado de `propose` es la lectura directa elegida por la calibración de la campaña principal. El método `other_form` identifica el control de lectura emparejada bajo esta configuración sellada. La selección y el entrenamiento de la rama son dos operaciones distintas. El fenotipo sí actualiza sus pesos en cada visita. El ADN llega a la evaluación con su metaaprendizaje ya realizado. [Política](policy_r13.py) · [Pesos y calibración](artifacts/selection.json)

```python
from active_r10 import LabelOracle
from arena_r13 import EVAL_IDS, PUBLIC, banks_for, schedule, sensor_roles
from development import advance, commit
from organism import Organism
from policy_r13 import TerminalController

rid = EVAL_IDS[0]
banks = banks_for(rid, sensor_roles("A", PUBLIC))
encounters = schedule(rid, 0, "EVAL", "main", 0, banks)
model = Organism(2, "dynamic")
adn = TerminalController.load()
assert adn.choice["form"] == "direct"

for t, visit in enumerate(encounters.events):
    event = visit.stream
    oracle = LabelOracle(visit.pool_y)
    choice = adn.propose(model, t, event.task, event.memory, visit.pool_x,
                         oracle.request, method="other_form")
    assert choice.support.indices == oracle.ordered and len(oracle.ordered) == 8
    guard = commit(model, choice.plan, event.task, t, event.memory)
    advance(model, event, guard)
    model.check()
    print(t, choice.plan.kind, choice.plan.action.source)
```

## Archivos de la investigación

| Archivo | Contenido |
|---|---|
| [Futuros y cálculo de la utilidad](fork_r13.py) | Intervención desde una copia del mismo organismo, continuación pública y puntuación de las doce visitas |
| [Generación de los escenarios](arena_r13.py) | Lectores históricos, ejemplos nuevos, orden condicionado y contadores del replay |
| [Entrenamiento](train_r13.py) y [muestras exactas](artifacts/models/sample.json) | Construcción de los suplementos con el mismo presupuesto y los mismos estratos |
| [Resumen docente](artifacts/models/training.json) | Tamaños, frecuencia de oportunidades y error de los cabezales |
| [Resultado principal](artifacts/summary.json) | Contrastes por linaje, factorial, decisiones, capacidades y resultados secundarios |
| [Resultado de la confirmación](analysis/confirmacion/summary.json) | Comparación directa y emparejada con escenas nuevas, incluidos los criterios definidos antes de esa prueba |
| [Verificación principal](analysis/verification.json) y [de la confirmación](analysis/auditoria_confirmacion.json) | Pesos reconstruidos, decisiones externas, repeticiones de intervenciones y controles desde datos crudos |
