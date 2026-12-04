# GALAXY.5.3 · Consolidación y generalización

La revisión de cierre enfrenta un solo organismo a familias de problemas con diferentes entradas y salidas. Incluye las tres pasadas, ajuste y prueba externa del veto de riesgo, adquisición inferida o indicada de contexto, banco fijo con el mismo ADN y diagnóstico del archivo y de las rutas. [Resultados y figura](RESULTS.md) · [Protocolo previo](PROTOCOL.md) · [Conclusión de la fase ampliada](../../CIERRE_PHASE_5.md)

## Ejecutar en el entorno de TT1

Desde la raíz del proyecto, el lanzador usa el entorno Mamba existente `ml-repro-pytorch`, la RTX 5090 para los lectores y hasta doce procesos de CPU para las trayectorias y la auditoría. Utiliza los cuatro archivos `unsealed.pt` locales de 3.5 y los pesos y futuros docentes de R13. Se conserva cada conjunto de decisiones y se verifica su huella antes de abrir los jueces.

```bash
g53=phase5_GALAXY/galaxy_5/galaxy_5_3
bash "$g53/run.sh" run_phase53.py
bash "$g53/run.sh" -m pytest -q --disable-warnings -p no:cacheprovider test53.py ../galaxy_5_2_r13/test_r13.py ../galaxy_5_2_r12/test_r12.py ../galaxy_5_2_r11/test_r11.py ../galaxy_5_2_r10/test_r10.py ../galaxy_5_2_r9/test_r9.py ../galaxy_5_2_r8/test_r8.py
```

La entrada anterior sirve para comenzar con el directorio de resultados vacío o reanudar la campaña. Al cerrar genera la figura y un manifiesto con la decisión científica. En una campaña completa verifica los archivos y sus huellas. La corrección del promedio adaptativo forma parte del lanzador reproducible. Cada colección de sensores, vida, capacidad y modalidad de contexto tiene su propia unidad persistida. [Lanzador](run_phase53.py) · [Cálculo de los sensores](sensors53.py) · [Núcleo determinista](sensor_entry53.py)

## Recuperar un organismo y hacer una inferencia congelada

Este ejemplo utiliza la vida 0 del panel principal, dos plazas residentes y enrutamiento inferido. La modalidad y la firma del lote son las únicas observaciones del router. La etiqueta verdadera del contexto se conserva del lado del evaluador para puntuar el resultado.

```python
from analysis53 import name
from common53 import ART
from life53 import Learner, environment, judge_targets
from neurodev_galaxy2.durability import load_json

panel, life = "principal", 0
record = load_json(ART / "decisions" / name(panel, life, 2, "inferred"))
organism = Learner.restore(record["arms"]["paired"]["checkpoint"])
task, domain, signature = environment(panel, life)[1][0]
before = organism.snapshot()
tag = organism.router.resolve(domain, signature, learn=False)
x, labels, arity, _ = judge_targets(panel, life)[task]
prediction = organism.body.prediction(tag, x, arity)
assert prediction.shape == labels.shape and organism.snapshot() == before
print(domain, tag, arity, len(prediction))
```

| Archivo | Contenido |
|---|---|
| [Organismo y presupuesto](anatomy53.py) | Menús físicos, características de R13, pesos por rama y dos bits de salida |
| [Experiencia](life53.py) | Reservorio, identidad inferida, adquisición, inferencia congelada, continuación y copias de control |
| [Resultado principal](artifacts/summary.json) | Panel, dominio, capacidad, acciones, transferencia, censura y comparaciones pareadas |
| [Ensayo de riesgo](artifacts/risk/summary.json) | Aciertos robustos, falsas protecciones e intervalos en dos futuros |
| [Intervenciones descriptivas](analysis/mechanisms.json) | Intercambio de rutas, lectura del archivo y comparación de reaprendizaje con metas idénticas |
| [Auditoría independiente](analysis/verification.json) | Reconstrucción de organismos, sensores, decisiones, curvas, bifurcaciones y contraste de cierre |

El [registro de cierre](analysis/closure.json) guarda por separado el término de la fase, los contrastes de exactitud y recuperación y la decisión sobre la hipótesis de superioridad. El sello final (`analysis/closure_seal.json`, archivo histórico) enlaza los resultados, sus auditorías y el informe.
