# GALAXY.5.2-R10 · Aprender qué evidencia pedir

R10 añade selección activa de ejemplos al ADN funcional. Antes de decidir si reutilizar o construir, el organismo elige 16 entradas de un banco de 64 para pedir sus etiquetas. El predictor aprendido, los prototipos de R9, los controles y las evaluaciones están disponibles en esta carpeta. [Resultados y decisión](RESULTS.md) · [Protocolo primario](PROTOCOL.md) · [Prueba adicional de tres ramas y novedad](THREE_BRANCHES.md)

## Ejecutar una decisión de desarrollo

Este ejemplo usa el entorno Mamba `ml-repro-pytorch`, un lector externo y un organismo de dos plazas residentes. La función que recibe el controlador sólo revela las etiquetas pedidas y contabiliza su coste. Se puede elegir `coverage`, `uniform`, `direct_pair`, `prototype`, `learned` o `placebo`. El decisor final usa la verificación directa congelada de R9. [Interfaz](organism_r10.py) · [Adquisición de soporte](active_r10.py)

```bash
r10=phase5_GALAXY/galaxy_5/galaxy_5_2_r10
bash "$r10/run.sh" - <<'PY'
from active_r10 import LabelOracle
from arena_r10 import load_banks, visits
from organism import Organism, fit_visit
from organism_r10 import ActiveDevelopmentController
from run_r10 import public_roles
from streams import EVAL_IDS

reader = EVAL_IDS[0]
sequence = visits(reader, 0, "EVAL", "primary", load_banks(reader, public_roles("A")))
model = Organism(2, "dynamic")
controller = ActiveDevelopmentController.load()

for t, visit in enumerate(sequence):
    event = visit.stream
    oracle = LabelOracle(visit.pool_y)
    action, support = controller.propose(
        model, t, event.task, event.memory, visit.pool_x, oracle.request, "learned"
    )
    model.apply(action, event.task, t)
    fit_visit(model, event)
    print(t, event.task, action.op, len(support.indices))
PY
```

La interfaz espera una matriz de 64 entradas con los ocho coeficientes sensoriales de R8. La función de consulta recibe una lista de índices y devuelve el mismo número de etiquetas −1 o +1 en ese orden. Las opciones `prototype` y `learned` incluyen las tres semillas desplegadas. Se usan los pesos actuales de las ramas residentes y archivadas para cada decisión. [Método elegido y parámetros](artifacts/selection.json) · [Entrenamiento del valor de consulta](artifacts/models/training.json)

## Reproducir la campaña y las comprobaciones

Desde la raíz de TT1, ejecutar en el orden mostrado.

```bash
r10=phase5_GALAXY/galaxy_5/galaxy_5_2_r10
bash "$r10/run.sh" -m pytest -q -p no:cacheprovider test_r10.py
bash "$r10/run.sh" run_r10.py
bash "$r10/run.sh" triads_r10.py
bash "$r10/run.sh" verify_r10.py
bash "$r10/run.sh" verify_extension_r10.py
bash "$r10/run.sh" figure.py
```

La campaña y la extensión están completas. Al ejecutarlas de nuevo, sus lanzadores comprueban las huellas de los resultados. Una ejecución interrumpida recupera las etapas, modelos y recorridos ya escritos. Las auditorías recalculan resultados numéricos desde los estados guardados. La RTX 5090 ejecutó el aprendizaje del selector y los lectores de GRID y SET. Los recorridos pequeños se distribuyeron en procesos CPU. Los manifiestos usan rutas absolutas de este equipo. [Entorno](artifacts/environment.json) · Sello primario (`artifacts/complete.json`, archivo histórico) · Sello de tres ramas (`analysis/three_branches/complete.json`, archivo histórico)

| Material | Contenido |
|---|---|
| [Resumen primario](artifacts/summary.json) | Recorridos, réplica, estrés, diagnóstico de dos ramas y criterios de adopción. |
| Decisiones (`artifacts/decisions`, archivo histórico) y puntuaciones (`artifacts/scores`, archivo histórico) | Índices solicitados y etiquetas, acción estructural, pesos por encuentro y evaluación externa. |
| Pares funcionales (`artifacts/pairs`, archivo histórico) | Aciertos con cuatro, ocho, doce y 16 etiquetas y acceso al caso que distingue las ramas. |
| [Extensión de tres ramas](analysis/three_branches/summary.json) | Identificación conjunta y detección de novedad con nuevas muestras. |
| [Auditoría primaria](analysis/verification.json) y [suplementaria](analysis/extension_verification.json) | Recorridos reconstruidos, conteos, intervalos, estabilidad numérica y predicciones externas. |
| [Figura](analysis/etiquetas_y_reconocimiento.png) | Acierto por presupuesto en los dos diagnósticos funcionales. |
