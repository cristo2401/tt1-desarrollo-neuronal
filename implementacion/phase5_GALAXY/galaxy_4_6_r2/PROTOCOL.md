# Protocolo prerregistrado GALAXY.4.6-R2

Versión V1. Congelar este archivo, código, pruebas, controles humanos y seis modelos de R1 antes de generar los nuevos contextos científicos. No optimizar después sobre evaluación.

## Replicación independiente

64 bloques: 32 SET_EPISODIC y 32 GRID_MULTISCALE. Cada bloque tiene datos, padre y fuente nuevos. Padre A: 2048 ejemplos, 256 updates; cualificación en 1024 ejemplos separados ≥85%. Sin remuestrear fallos; cobertura exigida ≥90% por familia.
Mismo generador y archivo FUNCTIONAL de R1: 256 programas únicos, ocho seleccionados + NOOP. Las semillas son nuevas; no se exige identidad con bancos antiguos.
B: 4096 ejemplos; inner 1024; outer 1024 sellados. ALL plasticity; sitio PRE_BODY y neutralidad comprobada. Probes 256, final independiente 1024. Los candidatos comparten checkpoint padre, corriente de minibatches y reglas de inicialización; las arquitecturas diferentes no tienen pesos idénticos.
RANK/MSE: los seis checkpoints de R1, tres semillas por objetivo, normalización congelada. Sin nuevos updates ni reentrenamiento.
Primaria: RANK−BEST256 ≥0,5 pp, IC95% inferior >0, promedio no negativo en ambas familias y cobertura suficiente. MSE−BEST256 y RANK−MSE secundarios.
Control estático igualado exactamente en parámetros Q al candidato elegido por RANK; no igualado en MAC ni morfología. Medir NOOP y oráculo finito retrospectivo (optimista, no selector utilizable).

## Descubrimiento espacial

Piloto: ocho GRID_MULTISCALE. Evaluación: 32 GRID_MULTISCALE; ocho GRID_LOCAL y ocho GRID_DISTANT como transferencia secundaria. Sin adaptación al resultado outer.
Banco común de 512 programas únicos, máximo 8000 intentos; misma gramática G1 y mutaciones, profundidades 1/2/4/8, uno de cada cuatro intentos desde raíz nueva. Fallos y duplicados registrados, sin sustituciones tras entrenamiento.
Cuatro fábricas, ocho candidatos + NOOP:
- UNIFORM: muestra sin reemplazo del banco.
- FUNCTIONAL: archivo original, alterna estado vivo/no vivo.
- CONTEXT: mismas celdas span/order y calidad original, colapsando la coordenada de memoria; sin cuota de estado en tarea de una llamada.
- SPATIAL: seis candidatos de celdas posicionales con respuesta estable y ruta entrenable, más dos de diversidad CONTEXT; si faltan elegibles, completar con CONTEXT, registrándolo.
Descriptor SPATIAL sin etiquetas: tres inicializaciones, entradas aleatorias fijas, respuesta de media de salida a inversión de cada eje, perturbaciones finitas de ocho posiciones, interacción no lineal y gradiente de contraste posicional. Celdas: eje dominante, magnitud discretizada de no linealidad y dispersión de influencia. Calidad penaliza escala extrema. Sin selección por canal objetivo ni fórmula de tarea; no contiene convoluciones humanas.

## Horizonte a presupuesto igual

SHORT: nueve candidatos ×256 =2304 updates.
HALVING: nueve ×128 + tres ×384 =2304.
EXPLORE: nueve ×128 + dos mejores y uno uniforme de los siete restantes ×384 =2304.
Se usa una cinta de 512 updates por candidato, prefijos compartidos, mismo optimizador/RNG. Promociones quedan selladas a 128 antes de observar 256/512. SHORT decide a 256; las otras a 512 entre promovidos. Desempates por orden determinista.
Se entrenan contrafactuales compartidos para medir las políticas; el coste físico de investigación se informa separado del presupuesto lógico de despliegue. Cada elección final se evalúa desde el mismo padre con 1024 updates independientes: total lógico 3328.
Piloto elige entre HALVING/EXPLORE según mayor ganancia inner-final respecto a SHORT de SPATIAL, exigiendo ≥0,5 pp y al menos 4/8 bloques positivos. Si ninguno pasa, usar SHORT sin declarar hipótesis confirmatoria de horizonte. Empate favorece HALVING.
Las elecciones en evaluación se sellan antes de cualquier entrenamiento final; ningún resultado final/outer vuelve al buscador.

Primaria fábrica, en GRID_MULTISCALE y SHORT fijo: SPATIAL−UNIFORM ≥1 pp e IC95% inferior >0; SPATIAL−CONTEXT ≥0,5 pp e IC95% inferior >0; precisión absoluta SPATIAL ≥55%. Se exigen todos, sin escoger el contraste favorable.
Primaria horizonte, si elegida política distinta de SHORT: SPATIAL/política−SPATIAL/SHORT ≥0,5 pp e IC95% inferior >0. Resto de fábricas/horizontes, RANK/MSE y familias de transferencia son secundarios. No se declara éxito global por escoger una entre varias hipótesis.
Se evalúa RANK/MSE congelado con características a 256 como análisis secundario de cambio de distribución (cinta más larga); no es réplica exacta.

## Controles externos y retención

En los 48 bloques espaciales de evaluación:
1. Testigo DSL humano Q de 768 parámetros, neutral PRE_BODY, mismo padre y B1024.
2. MLP ordenada 384→8 tanh→2 (3098 parámetros), A256 luego B1024.
3. CNN Conv2d 48→4, kernel1×3, padding0×1, tanh y cabeza32→2 (646 parámetros), A256 luego B1024.
Expertos son arquitecturas completas, no implantes causales comparables; no se remuestrea su cualificación A. Guardar A y B. No ajustar sus hiperparámetros al test.
Controles humanos, etiquetas outer y resultados de auditoría quedan fuera del namespace científico.

A y B separados: precisión global, segunda llamada, reset/permutación Q y todo el estado, A tras B y daño respecto al padre. No entrenamos replay ni protección A aquí. Memoria útil en B no equivale a aprendizaje continuo resuelto.

## Estadística, seguridad y contabilidad

Unidad independiente = bloque, no candidato ni ejemplo. Bootstrap emparejado 10000 réplicas, estratificado y ponderado igual por familia en la réplica. IC95% por contraste, no intervalos simultáneos; familias primarias separadas, sin claim global de control FWER.
Conservar fallos numéricos (puntuación cero), no excluir ganadores desfavorables; cobertura y pérdidas explícitas.
Informar parámetros, MAC de Q por ejemplo, bytes de estado, updates lógicos/físicos, fallos, segundos wall y suma de CPU (diferentes).
Red deshabilitada y mounts de código mínimo; checkpoints R1 de lectura, resultados antiguos y testigos inaccesibles. Estado de episodio se reinicia al límite, rollback padre comprobado.
Cualquier bug descubierto tras congelación requiere registro de desviación y nuevo sello, no modificación silenciosa. No se reabre un criterio por no obtener mejoras.
