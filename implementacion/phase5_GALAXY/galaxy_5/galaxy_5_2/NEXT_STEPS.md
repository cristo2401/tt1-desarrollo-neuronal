# Propuesta de GALAXY.5.2 R2

El piloto anterior está terminado. Esta propuesta todavía no está ejecutada y no permite reutilizar sus etiquetas externas para seleccionar otra política y presentarla como confirmatoria.

## Objetivo

Mejorar la disponibilidad de piezas con memoria espacial y mantenimiento multillamada, y distinguir con experimentos nuevos qué parte depende de la fábrica, el entrenamiento y la selección. Mantener una implementación simple mientras no exista una ventaja demostrada de añadir otro controlador neuronal o RL.

## Primero corregir cobertura, no el resultado histórico

La lectura exploratoria de GRID encontró siete éxitos, tres bancos con rutas espaciales y de estado potenciales que no entraron al menú, dos menús que sí las incluyeron sin resolver y cuatro bancos sin esa combinación. Usar esta evidencia para fijar un protocolo nuevo, no para reemplazar esos contextos fallidos.

Comparar, con igual presupuesto de programas propuestos y evaluaciones:

1. Muestreo 5.2 original de piezas con estado más exploración uniforme.
2. Diversidad conjunta por transmisión temporal y sensibilidad a estructura espacial, sin etiquetas y sin exigir que una pieza contenga literalmente SHIFT_Y. Las sondas deben detectar función, no memorizar una solución de esta tarea.
3. La misma búsqueda con mutaciones locales orientadas a completar rutas tipadas, declarando ese sesgo y sin introducir una CNN/GRU humana como candidato.

El menú no debería descartar todas las piezas porque haya dos viables en vez de cuatro: debe registrar cobertura incompleta y completar plazas con exploración dentro del presupuesto fijado. Esta regla sólo se validará sobre semillas nuevas. Mantener una fracción aleatoria de candidatos aparentemente débiles para auditar falsos negativos.

## Separar escritura, mantenimiento y lectura

Antes de exigir aprender todo simultáneamente, medir en sondas sin etiquetas: si una perturbación de entrada se escribe, si sobrevive varios distractores y si puede modificar una salida posterior. Probar varios niveles de ruido y demoras; no premiar simplemente magnitud de activaciones ni inestabilidad recurrente.

Entrenar con un currículo multidemora fijado y compararlo con mezcla simultánea, igualando actualizaciones y contabilizando llamadas/MAC. Mantener evaluación nunca vista con demora mayor. La mejora SET de 5.2 es parcial y no justifica asumir que un currículo basta para GRID.

## Selección y conservación

LONG casi agotó el techo de su menú, pero es caro. Comparar SHORT original, una puntuación corta que incorpore sondas funcionales, ridge/otro predictor sólo si existe conjunto de entrenamiento independiente, LONG y uniforme. Medir calidad y coste total, no sólo precisión final. No trasladar el ensemble 5.1 a estas características sin adaptar y validar su distribución.

Conservar A/B/C con criterios por tarea. Añadir después cambios de presupuesto que obliguen realmente a reutilizar, con controles de aislamiento y replay. No forzar acción no aislada sólo para obtener diversidad de decisiones. Evaluar conservación del uso de estado además de precisión, especialmente si otra fuente de información empieza a permitir atajos.

## Pruebas que deben seguir separadas

Mantener el puente a las arenas originales y el GRU convencional. La exactitud del archivo al reactivar una rama es una propiedad técnica, no una prueba de regeneración aprendida. Repetir daño y reparación sólo con lesión verificada y censura explícita. La memoria estructural y enseñanza de Phase 6 seguirán siendo una etapa diferente.

Fijar tamaño muestral, umbrales y análisis antes del entrenamiento nuevo. No cerrar la fase por una sola semilla perfecta, una tarea binaria fácil o un intervalo secundario apenas positivo. Un avance suficiente debería combinar cobertura por familia, dependencia causal del estado, persistencia temporal y conservación, sin ocultar el coste de búsqueda.
