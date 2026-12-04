# GALAXY.5.2-R12 · ADN para reutilizar, adaptar y construir

R12 entrena un controlador de desarrollo a partir de los efectos de distintas acciones sobre copias del mismo organismo. Cada decisión utiliza ocho etiquetas activas. El controlador puede reutilizar una rama y seguir aprendiendo, adaptarla durante el encuentro con protección del replay anterior, o construir y decidir qué hacer con el espacio ocupado. Se han completado la calibración, cinco escenarios externos, la comparación con R11, dos pruebas de conservación y la verificación desde señales crudas. [Resultados y decisión científica](RESULTS.md) · [Protocolo](PROTOCOL.md)

## Reproducir en el entorno Mamba

Desde la raíz de TT1, los siguientes comandos usan el entorno existente `ml-repro-pytorch`. Los lectores y las seis redes de los dos objetivos se ejecutaron con la RTX 5090. Los recorridos contrafactuales y sus verificaciones se distribuyeron entre procesos de CPU. El número de etiquetas, el replay y los pasos de entrenamiento están igualados entre opciones. [Entorno registrado](artifacts/environment.json)
 
```bash
r12=phase5_GALAXY/galaxy_5/galaxy_5_2_r12
bash "$r12/run.sh" -m pytest -q --disable-warnings -p no:cacheprovider test_r12.py ../galaxy_5_2_r11/test_r11.py ../galaxy_5_2_r10/test_r10.py ../galaxy_5_2_r9/test_r9.py ../galaxy_5_2_r8/test_r8.py
bash "$r12/run.sh" execute_r12.py
bash "$r12/run.sh" verify_r12.py
bash "$r12/run.sh" followup_r12.py
bash "$r12/run.sh" factorial_r12.py
bash "$r12/run.sh" verify_extensions.py
bash "$r12/run.sh" figure.py
```

`execute_r12.py` es la entrada de la campaña, incluido el entrenamiento. Si ya existe un resultado completo verifica las huellas y termina. En una ejecución interrumpida utiliza estados docentes, calibraciones y decisiones ya guardados. El lanzador conserva la versión registrada y aplica una corrección de serialización a los identificadores de contexto del informe. Las extensiones usan sus propias carpetas y sellos. [Lanzador](execute_r12.py) · [Enmienda de exportación](EXPORT.md) · Estado completo (`artifacts/complete.json`, archivo histórico)

## Usar el ADN sobre un organismo

El ejemplo se puede ejecutar con `bash "$r12/run.sh" -`. Mantiene el mismo organismo a lo largo de doce encuentros y solicita sus propios ejemplos. El controlador recibe únicamente la función de consulta. `commit` aplica el cambio estructural y prepara la protección del encuentro si la acción lo requiere. `advance` consume la experiencia real con esa modalidad de aprendizaje.

```python
from active_r10 import LabelOracle
from development import advance, commit
from organism import Organism
from policy_r12 import DevelopmentController
from world_r12 import EVAL_IDS, PUBLIC, banks_for, sensor_roles, world

reader = EVAL_IDS[0]
banks = banks_for(reader, sensor_roles("A", PUBLIC))
events, _ = world(reader, 0, "EVAL", "main", banks)
organism = Organism(2, "dynamic")
controller = DevelopmentController.load()

for t, visit in enumerate(events):
    event = visit.stream
    oracle = LabelOracle(visit.pool_y)
    answer = controller.propose(
        organism, t, event.task, event.memory, visit.pool_x, oracle.request
    )
    assert answer.support.indices == oracle.ordered and len(oracle.ordered) == 8
    guard = commit(organism, answer.plan, event.task, t, event.memory)
    advance(organism, event, guard)
    organism.check()
    print(t, answer.plan.kind, answer.rejects_branches)
```

`answer.rejects_branches` registra si el soporte descarta todas las ramas anteriores. El campo `answer.plan.kind` indica la acción tomada. Una incompatibilidad observada puede conducir a reutilizar una rama que ya es un buen punto de partida. `method="r11"` despliega la referencia con el mismo presupuesto. El controlador largo es el valor por defecto de esta revisión experimental. [Política entrenada](policy_r12.py) · [Acciones y actualización protegida](development.py) · [Modelo y umbrales elegidos](artifacts/selection.json)

## Datos y verificaciones

| Material | Contenido |
|---|---|
| [Ajuste docente](artifacts/models/training.json) | Linajes, estados, alternativas y diagnóstico de predicción |
| [Resultados principales](artifacts/summary.json) | Transferencia, retención, utilidad, ablaciones y decisiones ante peticiones conocidas, cercanas y lejanas |
| [Seguimiento del efecto de una decisión](analysis/continuation/summary.json) | 768 estados nuevos con dos políticas de continuación y medidas hasta el encuentro doce |
| [Capacidad y cercanía](analysis/capacity_similarity/summary.json) | Comparación factorial sobre 384 situaciones en cada una de cuatro celdas |
| [Auditoría principal](analysis/verification.json) | Pesos reconstruidos con una segunda implementación, paridad con R11 y resultados de los lectores en crudo |
| [Auditoría de las extensiones](analysis/extension_verification.json) | Recuento de continuaciones, recibos y contrastes emparejados |
| [Figura](analysis/decisiones_r12.png) | Comparación global y respuesta del ADN a la capacidad y al ajuste funcional |
