# GALAXY.5.2-R9 · Metaaprendizaje para decidir cuándo reutilizar

Antes de crear una rama nueva, el controlador compara lo que pide la tarea con lo que ya hacen las ramas residentes y archivadas. R9 implementa reconocimiento por prototipos, margen, contraste supervisado y una comprobación directa sobre los mismos 16 ejemplos. La campaña, el diagnóstico de identificabilidad y la réplica están completos. [Resultados y decisión de fase](RESULTS.md) · [Protocolo primario](PROTOCOL.md) · [Prueba entre ramas parecidas](AMBIGUITY.md) · [Protocolo de réplica](REPLICATION.md)

## Usar el controlador con el organismo de R8

Desde la raíz de TT1 se puede recorrer una secuencia guardada con el controlador recomendado. La acción se obtiene antes del entrenamiento de ese encuentro. El ejemplo usa dos plazas residentes, una plaza de archivo y los lectores sensoriales de la campaña.

```bash
r9=phase5_GALAXY/galaxy_5/galaxy_5_2_r9
bash "$r9/run.sh" - <<'PY'
from adn_r9 import DevelopmentController
from arena_r9 import EVAL_IDS, PUBLIC, banks_for, encounters
from organism import Organism, fit_visit

lineage = EVAL_IDS[0]
banks = banks_for(lineage, PUBLIC)
sequence = encounters(lineage, 0, "EVAL", 0, "iid", banks)
organism = Organism(2, "dynamic")
controller = DevelopmentController.load("direct")

for visit, encounter in enumerate(sequence):
    action = controller.propose(
        organism, visit, encounter.task, encounter.support, encounter.memory
    )
    organism.apply(action, encounter.task, visit)
    fit_visit(organism, encounter)
    print(visit, encounter.task, action.op)
PY
```

El soporte público es una matriz de 16 observaciones de ocho coeficientes y un vector de 16 etiquetas con valores −1 y +1. La memoria de repetición contiene las observaciones guardadas, sus etiquetas y sus identificadores de contexto. El límite validado es de una o dos plazas residentes por organismo. Para usar el reconocedor aprendido se puede pasar `"metric"`. Este nombre recupera el método elegido en calibración. También se puede escoger `"proto"`, `"margin"`, `"contrast"` o `"joint"` para reproducir una intervención específica. La opción `topology="fixed"` requiere un organismo creado con `"fixed"`. [Interfaz y validaciones](adn_r9.py) · [Método y umbrales calibrados](artifacts/choice.json)

## Reproducir y verificar

Ejecutar desde la raíz de TT1. El lanzador usa el entorno Mamba existente `ml-repro-pytorch`. Las salidas completas hacen que los tres primeros comandos de campaña verifiquen los manifiestos y terminen. En una campaña interrumpida se recuperan los bloques ya escritos por etapa, modelo o linaje. La auditoría vuelve a ejecutar las actualizaciones del fenotipo y las comprobaciones desde sensores crudos.

```bash
r9=phase5_GALAXY/galaxy_5/galaxy_5_2_r9
bash "$r9/run.sh" -m pytest -q -p no:cacheprovider test_r9.py
bash "$r9/run.sh" run_r9.py
bash "$r9/run.sh" ambiguity_r9.py
bash "$r9/run.sh" replicate_r9.py
bash "$r9/run.sh" verify_r9.py
bash "$r9/run.sh" figure.py
```

El ajuste de los codificadores y la inferencia sensorial usaron la RTX 5090. Los recorridos externos se distribuyeron entre procesos CPU. Los manifiestos guardan las rutas absolutas y las huellas del espacio de trabajo original. El diagnóstico y la réplica tienen manifiestos propios. [Entorno registrado](artifacts/environment.json) · Sello primario (`artifacts/complete.json`, archivo histórico) · Sello del diagnóstico (`analysis/ambiguity/complete.json`, archivo histórico) · Sello de la réplica (`analysis/replication/complete.json`, archivo histórico) · Sello de la auditoría e interfaz (`analysis/verification_seal.json`, archivo histórico)

| Datos para análisis | Contenido |
|---|---|
| [Selección](artifacts/choice.json) | Métodos, grillas y umbrales elegidos en calibración. |
| [Campaña](artifacts/summary.json) | Precisión por presupuesto, contrastes pareados, oportunidades de reutilización e intervenciones. |
| Decisiones (`artifacts/decisions`, archivo histórico) y puntuaciones (`artifacts/scores`, archivo histórico) | Acciones y estados por encuentro, mediciones antes de entrenar, después de un paso y al final. |
| [Identificación](analysis/ambiguity/summary.json) | Éxito al distinguir las dos ramas según diferencia entre reglas y cobertura del soporte. |
| [Réplica](analysis/replication/summary.json) | Reglas equilibradas y desequilibradas, comparación con R8 y evaluación de la política conservadora. |
| [Auditoría](analysis/verification.json) | Reconstrucciones, conteos por linaje y equivalencia con el recorrido desde señales crudas. |
