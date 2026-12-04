# GALAXY.2 R1.3 Resultados de la corrección

Fecha: 15 de octubre de 2026.

La ejecución anterior está detenida. R1.3 pasó la validación técnica y completó un piloto de
72 linajes y 36 pares contextuales. Los nuevos resultados permiten continuar investigando con
controles corregidos; no establecen superioridad general ni cierran GALAXY.2.

## Correcciones verificadas

- NOOP independiente del programa en salida, gradientes efectivos, clipping y optimización.
- Desplazamiento vertical en GRID, escritura explícita de estado y operaciones matriciales
  composicionales para SET y GRID, con las restricciones descritas en el protocolo.
- Adaptación evaluada con datos separados; las métricas de memoria no observadas quedan ausentes.
- Campeón seleccionado antes de abrir los paneles locked y frozen.
- Semillas derivadas por rol, sin coincidencias exactas de datasets con el piloto R1.1 inspeccionado.
- Publicación atómica, hashes, bloqueos y checkpoints cada 16 pasos.

La suite completa pasó **48 pruebas**, incluyendo reanudación en CPU y CUDA. Ruff no encontró
problemas en los archivos modificados revisados. El aislamiento comprobó el wheel core-only activo
y ninguna importación prohibida.

Una prueba adicional terminó mediante SIGKILL un trabajador aislado que ya había guardado un
checkpoint. Al reanudar, el resultado tuvo exactamente el mismo hash final y los mismos 101 eventos
del atlas que el linaje continuo correspondiente. Esto verifica recuperación de un proceso
interrumpido, no una garantía contra corrupción física de disco.

Artefactos: pruebas (`../artifacts/r1_3_validation/tests.xml`, archivo histórico),
[lint](../artifacts/r1_3_validation/ruff.json),
[interrupción real](../artifacts/r1_3_sigkill_resume_audit.json),
[independencia de paneles](../artifacts/r1_3_validation/panel_independence.json).

## Piloto de búsqueda

Se completaron **72 de 72 linajes**, cubriendo doce mecanismos y seis métodos, con **2.304
candidatos cortos** y cero fallos numéricos registrados. Las 504 evaluaciones NOOP calculadas
representaron 84 identidades distintas compartidas entre métodos; ninguna identidad produjo
resultados distintos entre métodos. Se reutilizaron controles dentro de cada linaje sin volver a
entrenarlos para cada candidato.

Ejemplos descriptivos de los campeones MAP-Elites frente al NOOP corregido:

| Mecanismo | Diferencia de precisión frozen |
|---|---:|
| SET_COPY | +26,37 puntos porcentuales |
| SET_COMPOSITION | +8,59 puntos porcentuales |
| SEQUENCE_ROUTING | +2,54 puntos porcentuales |
| GRID_DISTANT | +2,34 puntos porcentuales |
| GRID_LOCAL | 0,00 puntos porcentuales |
| GRID_EPISODIC | −1,37 puntos porcentuales |

Hay una sola réplica independiente de búsqueda por combinación mecanismo/método. Las réplicas
internas de entrenamiento no convierten esto en evidencia confirmatoria. Estas diferencias tampoco
demuestran superioridad frente a todos los estáticos ni que MAP-Elites sea el mejor buscador.

Entre los 72 campeones hubo ocho con desplazamiento vertical, cinco con escritura explícita y
cinco con aplicación matricial entre tokens. La presencia de una operación no prueba su utilidad
causal: faltan ablaciones de estado, vecindario e interacciones en tareas retenidas.

[Estado y resultados completos](../artifacts/r1_3_pilot_cpu/status.json).
[Auditoría de integridad](../artifacts/r1_3_integrity_audit.json).

## Atlas contextual

Se evaluaron doce programas elegidos por la regla previa de campeón MAP, cada uno en tres
receptores. Todos completaron inserción neutral, aprendizaje A→B, inferencia congelada, retorno a A,
control desde cero y lesión/reparación separada.

Las medias descriptivas de los 36 contextos fueron:

| Contraste | Diferencia media |
|---|---:|
| Retención de A, candidato menos NOOP | +0,00054 |
| Precisión de B, candidato menos NOOP | +0,00336 |
| AUC al volver a A, candidato menos NOOP | +0,00129 |
| AUC al volver a A, candidato menos cuerpo fresco | +0,04470 |

La última diferencia refleja la ventaja de una historia previa de aprendizaje frente a empezar
desde cero; no puede atribuirse exclusivamente al programa implantado. El contraste causal más
directo es candidato frente a NOOP, cuyos efectos medios fueron pequeños y heterogéneos.
Los contextos están anidados en doce linajes, no son 36 réplicas independientes.

Esta primera colección sí aporta relaciones entre pieza, receptor y ubicación que antes no se
medían. Todavía no demuestra generalización a modalidades con interfaces incompatibles ni ventaja
robusta de memoria estructural.

[Resultados contextuales](../artifacts/r1_3_context_pilot_cpu/summary.json).

## Uso del equipo

El benchmark de estas redes pequeñas favoreció al Ryzen 9 9950X con un hilo por proceso:

| Configuración medida | Evaluaciones por segundo incluyendo arranque |
|---|---:|
| CPU, un proceso | 6,46 |
| CPU, cuatro procesos | 22,25 |
| CPU, ocho procesos | 41,84 |
| CPU, doce procesos | 59,12 |
| CUDA, un proceso | 4,39 |

Son configuraciones medidas, no una comparación contra el máximo rendimiento posible de la 5090
libre. vLLM ocupaba aproximadamente 25 GB de VRAM y permaneció intacto. Los procesos CPU del piloto
ocultaron CUDA para evitar que las comprobaciones del optimizador abrieran contextos innecesarios.

El cambio de comprobaciones de finitud preservó exactamente los hashes de pesos dentro de cada
dispositivo. Su mejora aislada en CUDA fue pequeña, alrededor del 2%; no se atribuye a ese cambio
la aceleración total. Las mejoras principales son reutilizar NOOP, mantener datos residentes,
reducir trabajo repetido y elegir paralelismo adecuado para modelos pequeños.

Los trabajadores del piloto tardaron entre 3,62 y 5,80 segundos por linaje, con mediana 4,61.
El piloto tiene presupuestos bastante menores que la campaña canónica anterior: estos tiempos
no deben extrapolarse directamente a una campaña completa ni interpretarse como igual rigor en
una fracción de su tiempo. Se debe calibrar un linaje a escala completa antes de publicar una ETA.

Los artefactos nuevos ocupan aproximadamente 317 MB para búsqueda, 34 MB para contextos y 7 MB
para la prueba de interrupción, además de la copia histórica y los benchmarks.

[Benchmark](../artifacts/r1_3_benchmarks_cpu_isolated/summary.json).

## Decisión

La infraestructura corregida está validada para continuar. La campaña diaria antigua no se
reactivó y el piloto terminó sin iniciar trabajo adicional automáticamente.

El siguiente paso científico es congelar una campaña independiente a partir de esta calibración,
con más linajes, ablaciones funcionales, controles igualados y evaluación externa. Retención y daño
deben evaluarse mediante el protocolo contextual real, no mediante proxies estacionarios.
Gate U, su replicación y el factorial permanecen pendientes. GALAXY.3 sigue sin autorización de avance.

La separación entre garantías técnicas y conclusiones científicas es deliberada: haber arreglado
el laboratorio no significa haber demostrado todavía todas las hipótesis del organismo.
