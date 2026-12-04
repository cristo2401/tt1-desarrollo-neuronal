# GALAXY.2 R1.3 Presupuesto calibrado y continuación

Fecha: 15 de octubre de 2026.

Se detuvo `jarbis-vllm.service` y se liberaron aproximadamente 25 GiB de VRAM. La calibración
del embudo completo favoreció CPU para esta carga. La continuación independiente quedó iniciada
con doce trabajadores CPU, sin reducir el presupuesto científico por programa. vLLM permanece
instalado; sólo se detuvo su servicio.

## Mediciones completas y límite de CUDA

| Configuración | Carga | Resultado | Tiempo observado |
|---|---|---:|---:|
| CPU, 6 procesos | Uniforme y MAP en SET_COPY, SEQUENCE_EPISODIC y GRID_DISTANT | 6/6 completos | 4 min 20 s |
| CUDA, 6 procesos | La misma configuración y semillas | 2/6 completos al límite | 10 min 1 s, censurado |
| CPU, 12 procesos | Los seis métodos en SET_COPY y SEQUENCE_EPISODIC | 12/12 completos | 10 min 49 s |

CUDA se pausó al alcanzar el límite de calibración fijado antes de iniciarla. Sus cuatro linajes
parciales conservan checkpoints; no se reporta una duración completa ficticia ni se cuentan como
resultados terminados. La VRAM libre nunca bajó de 26300 MiB en las muestras: la falta de VRAM
no explica su menor rendimiento. No se han explorado exhaustivamente todos los esquemas posibles
de batching, concurrencia o compilación GPU; la conclusión es sobre estas configuraciones medidas.

La segunda medición CPU amplió los métodos, por lo que no es una comparación aislada de seis
contra doce procesos. Once trabajadores tardaron entre 210 y 287 segundos, y uno de evolución
regularizada necesitó 645 segundos. La mediana fue 237 s y la media 269 s. Los doce completaron
512 candidatos cortos, 96 promociones medias y 16 largas, sin fallos numéricos. En las muestras
quedaron al menos 37,01 GiB de RAM disponibles y no se usó swap.

Los tiempos incluyen arranque, búsqueda, entrenamiento, checkpoints y validación. El escritorio
estuvo activo y se realizaron comprobaciones breves de validación/inferencia; no son medidas de
un sistema dedicado sin actividad de fondo. [Artefacto de decisión](../artifacts/r1_3_budget_calibration/summary.json).

## Duración y recursos de la campaña

La nueva matriz tiene 288 linajes: doce mecanismos, seis métodos y cuatro réplicas independientes
de búsqueda. Mantiene 512 candidatos cortos por linaje y el embudo completo. El protocolo, las
semillas y el análisis se congelaron antes de iniciar la ejecución. Ningún resultado de calibración
ni del piloto se suma a sus observaciones.

Una extrapolación ideal a cola llena con los tiempos observados da 1,79 h. Repetir lotes dominados
por el trabajador más lento da aproximadamente 4,32 h. Se comunica **2–4,5 horas para la búsqueda**
como rango operativo aproximado, no como intervalo estadístico ni garantía. Faltan mecanismos
en la calibración temporal y pueden aparecer programas más costosos. Las pruebas contextuales
y el análisis son etapas adicionales; esto no es una ETA para cerrar toda GALAXY.2.

La sesión actual tiene un límite de seis horas para no requerir intervención cada dos horas,
según la [enmienda operativa](./R1_3_OPERATIONAL_AMENDMENT.md), y puede reanudarse sin cambiar la matriz. El
servicio usa prioridad reducida, cuota de doce CPU lógicas, umbral de presión de memoria de
32 GiB y límite de 40 GiB. El monitor reserva RAM y disco y se detiene ante fallos. No se instala
autoarranque ni se reabre vLLM. Véase la [operación y reanudación](./R1_3_OPERATION.md).

## Comprobaciones antes del arranque

Pasaron 58 pruebas, incluyendo reanudación CPU/CUDA, neutralidad NOOP, intervención causal del
estado, rechazo de matrices incompletas y validación del código de análisis congelado. Dos tests
antiguos importaban directamente las clases del árbol de desarrollo R2 mientras el runner usaba
el wheel aislado; se corrigieron sus imports para usar el mismo adaptador. El código científico
R1.3 permaneció inalterado, con hash
`c1f5a633607312fd2a68fd7e68e241350e5ae3ad29c6e5004a892a3f47c8fe07`.

Una prueba de integración independiente completó 24 linajes pequeños, análisis, ablaciones de
estado y doce pares contextuales. Al relanzarla validó y reutilizó lo terminado. Esta prueba tampoco
se incluye como evidencia científica. Las herramientas nuevas viven fuera del motor congelado
y tienen su propio manifiesto de integridad.

Pruebas técnicas (`../artifacts/r1_3_budget_validation/tests_final.xml`, archivo histórico).
[Prueba de integración](../artifacts/r1_3_pipeline_test/pipeline_status.json).
[Protocolo independiente](./R1_3_DISCOVERY_PROTOCOL.md).

## Interpretación de la memoria

En los 18 campeones episódicos del piloto, la contribución del estado a precisión fue casi nula.
En los dos linajes SEQUENCE_EPISODIC de la primera calibración completa, el estado correcto
superó al intercambiado entre episodios por 4,36 y 5,65 puntos porcentuales. Es evidencia
exploratoria de uso útil del estado en esos modelos; la ventaja frente a un NOOP entrenado fue
menor, 2,08 y 0,22 puntos respectivamente. Cambiaron también semillas y programas respecto al
piloto, de modo que no se atribuye causalmente la diferencia al presupuesto.

GALAXY.2 no necesita que cada pieza gane en cada problema para construir un atlas interesante.
Sí necesita distinguir utilidad, mecanismo causal y limitaciones. Las fases posteriores aprenderán
compatibilidad y desarrollo sobre esa evidencia; no se da por hecho que resolverán memoria ni
se modifica el gate para aprobar anticipadamente. El [diagnóstico completo](./R1_3_MEMORY_DIAGNOSTIC.md)
explica los límites y su incorporación a la nueva campaña.
