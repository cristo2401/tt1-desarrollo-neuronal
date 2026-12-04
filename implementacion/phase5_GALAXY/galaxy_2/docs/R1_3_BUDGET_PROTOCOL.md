# GALAXY.2 R1.3 Calibración de presupuesto

La siguiente campaña necesita tiempos del embudo completo, no extrapolaciones del piloto pequeño.
La calibración queda separada de la evidencia científica: sus semillas y resultados no se incorporarán
a una campaña posterior ni servirán para elegir métodos por su precisión.

## Diseño previo a la medición

Se ejecutarán seis linajes fijados en `configs/budget_calibration_r1_3.json`: búsqueda uniforme y
MAP-Elites en SET_COPY, SEQUENCE_EPISODIC y GRID_DISTANT. Cubren un problema sencillo, estado
entre llamadas y relaciones espaciales; no representan por sí solos toda la variación de coste.

Se conserva el embudo completo: 512 candidatos cortos de 32 actualizaciones, 96 promociones
medias de 128 actualizaciones con tres semillas, y 16 largas de 512 con ocho semillas. Se incluyen
paneles locked independientes, adaptación y controles estáticos del campeón. La caché NOOP y
los checkpoints son los mismos de la ejecución científica.

Primero se comparan CPU y CUDA en seis trabajadores, sin vLLM. Si la presión de memoria o un
fallo numérico impide completar una configuración, se registra el fallo y se detiene el despacho;
no se borra ni reemplaza por una observación favorable. Cada dispositivo usa su propia carpeta.
El tiempo incluye arranque, verificación, búsqueda, entrenamiento, escritura y validación final.
Los hashes exactos se exigen al reanudar dentro del mismo dispositivo; no se presupone igualdad
bit a bit CPU frente a CUDA.

Antes de iniciar CUDA se establece un límite operativo de `max(600 segundos, dos veces el
tiempo completo de CPU)`. Si CUDA no termina dentro de ese límite, se pausa conservando sus
checkpoints y se informa una duración censurada, nunca una duración completa inventada. Ese
límite basta para decidir el hardware si ya excedió el tiempo de CPU; no depende de la precisión.

La elección de hardware depende de tiempo y margen de RAM/VRAM, no de la precisión obtenida.
Si hace falta, una segunda medida de concurrencia comprobará la extrapolación a doce procesos.
Esa segunda medida usa `configs/budget_cpu12_r1_3.json`: los seis métodos en SET_COPY y
SEQUENCE_EPISODIC, con nuevas semillas. Así también comprueba la viabilidad del embudo completo
en enumeración, caminata y evolución, que no aparecen en la primera comparación CPU/CUDA.
No es un contraste aislado 6 contra 12 procesos sobre las mismas cargas: amplía la cobertura
de costes y mide el rendimiento operativo a doce, sin atribuir toda la diferencia al paralelismo.
Los intervalos de tiempo publicados serán estimaciones operativas, no intervalos estadísticos
de eficacia. Las pruebas no cambian los gates científicos ni abren plantillas humanas selladas.

## Decisiones científicas pendientes

La campaña independiente debe fijar semillas, tamaño de muestra y presupuesto antes de abrir sus
resultados. No habrá parada por resultados favorables ni ampliación automática hasta ganar.
Se separarán utilidad de los programas, diversidad funcional y superioridad del buscador.
GALAXY.2 no exige superar todas las tareas para que sus piezas sean útiles, pero el gate vigente
no se reinterpretará retrospectivamente para conceder un pase.

La memoria necesita distinguir uso causal del estado de mera presencia de una operación. Los
diagnósticos deberán incluir reinicio o permutación del estado y precisión por llamada, además
de la prueba contextual A→B→A. Aumentar el tiempo no elimina por sí solo los límites de la
interfaz vectorial de estado, de la gramática o del aprendizaje. Las fases posteriores aprenderán
compatibilidad y desarrollo sobre esta evidencia; no se presume que resolverán los fallos.

La replicación externa, Gate U y el factorial estructura por actualización siguen pendientes.
