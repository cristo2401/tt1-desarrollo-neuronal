# GALAXY.2 R1.3 Uso causal del estado

Las nuevas intervenciones distinguen contener estado de usarlo para resolver un episodio.
En el piloto pequeño el efecto fue casi nulo. En dos linajes de calibración con presupuesto
completo apareció una dependencia útil del estado, todavía insuficiente para afirmar una ventaja
general de memoria. Ambos conjuntos son diagnósticos y quedan fuera de la campaña independiente.

## Intervención sin entrenamiento

Se restaura el checkpoint anterior a la adaptación, se verifica su hash contra el resultado
publicado y se evalúan 1024 ejemplos nuevos. Se informa por separado la primera y segunda
llamada. En la segunda se compara el estado correcto con reiniciarlo y con intercambiarlo entre
episodios mediante ocho desplazamientos circulares sin autoemparejamiento. Los pesos permanecen
exactamente iguales. Los NOOP se restauran de sus propios checkpoints emparejados y son
invariantes a esas intervenciones.

El panel es común entre métodos y réplicas internas del mismo linaje/semilla. Las ocho
permutaciones y las réplicas internas de entrenamiento no son nuevas réplicas de búsqueda.
El código está en `tools/state_ablation.py`; sus pruebas detectan una memoria explícita construida
sólo para probar el diagnóstico y verifican la invariancia de un modelo sin estado. Ese modelo
de prueba no entra al buscador ni es un resultado de descubrimiento.

## Piloto pequeño

Se evaluaron todos los 18 campeones episódicos del piloto: tres mecanismos por seis métodos,
con una réplica de búsqueda. En 15 de los 18, tanto reiniciar como permutar el estado produjo
una diferencia media de precisión exactamente cero. Los efectos medios restantes estuvieron
entre −0,20 y +0,20 puntos porcentuales al reiniciar. Esto no prueba que todos sus logits sean
invariantes, pero sí muestra una contribución a precisión muy pequeña en este panel.

Estos resultados no justifican llamar memoria útil a la mera presencia de `WRITE_STATE`.
[Resultados del piloto](../artifacts/r1_3_state_ablation_pilot/summary.json).

## Dos linajes con el presupuesto completo

Se evaluaron ambos campeones SEQUENCE_EPISODIC de la primera calibración CPU, sin seleccionar
por resultado. Cada linaje tenía ocho réplicas internas de entrenamiento.

| Método | Segunda llamada | Estado natural menos reiniciado | Natural menos intercambiado | Candidato menos NOOP |
|---|---:|---:|---:|---:|
| Uniforme | 56,54 % | +2,81 pp | +5,65 pp | +0,22 pp |
| MAP-Elites | 58,40 % | +2,76 pp | +4,36 pp | +2,08 pp |

Los dos modelos aprovechan información que depende de la correspondencia correcta entre
episodios. Sin embargo, una caída al perturbar el estado no equivale a la ventaja frente a un
NOOP entrenado: esta última es menor, especialmente en uniforme. Tampoco se ha probado aquí
retención a largo plazo ni memoria entre tareas.

La diferencia respecto al piloto es compatible con la hipótesis de que hacen falta más búsqueda
y aprendizaje, pero no la demuestra: también cambiaron semillas, programas y paneles. Atribuirla
al presupuesto requeriría una comparación pareada específica de presupuestos.
[Resultados de calibración](../artifacts/r1_3_state_ablation_calibration/summary.json).

## Consecuencia para la siguiente campaña

La matriz independiente incluye esta intervención en todos los 72 campeones episódicos y
mantiene la secuencia A→B→A como medición distinta de retención/reaprendizaje. No se exige ganar
en todos los mecanismos para considerar una pieza interesante, pero no se concede un pase
de fase a partir de estas dos observaciones. Los límites de la interfaz vectorial, de las reglas
de búsqueda y del aprendizaje deben seguir siendo hipótesis separadas.
