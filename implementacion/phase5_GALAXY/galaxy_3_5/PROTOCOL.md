# GALAXY.3.5 Protocolo del piloto causal

Implementación autorizada el 15 de octubre de 2026. El plan se conserva como antecedente.
Este protocolo registra A y B antes de sus resultados; la reserva principal necesita un registro
posterior basado en el coste y precisión del piloto. No hay avance automático a GALAXY.4.

## Matriz y distribución

Doce bloques independientes, cuatro por SET, SEQUENCE y GRID. Cada bloque contiene P y cuatro Q,
cinco raíces tipadas independientes de cuatro a ocho genes, sin reutilización de linajes,
hashes canónicos o firmas de operaciones conocidas en los catálogos consultados. No se utilizan
programas humanos sellados ni resultados de tareas para seleccionar programas.

P recorre los cuatro estratos estado/no estado por LINEAR/no LINEAR. Las cuatro Q cubren esos
estratos con orden sorteado antes de ver resultados. Las piezas con estado requieren una
respuesta observable a estado aleatorio en un probe universal fijo. Es muestreo condicionado,
no una muestra uniforme de toda la DSL; la masa de propuesta previa a filtros se registra.

Tareas prefijadas: SET_COMPOSITION y SET_EPISODIC; SEQUENCE_ROUTING y SEQUENCE_EPISODIC;
GRID_MULTISCALE y GRID_EPISODIC. Dos semillas de datos, dos inicializaciones y ancho 16 en
PRE_BODY/POST_BODY: 192 bloques-contexto, 1.920 brazos centrales y hasta 5.376 con estáticos.

## Física y comparación

Dos ramas paralelas reciben la misma activación, con gates independientes y estados P/Q separados.
Un gate cerrado permite calcular su gradiente, pero no publica escrituras de estado nuevas.
Neutralidad se comprueba en logits, estado y escrituras, también con P establecida.

NOOP, P, Q0–Q3 y P+Q0–P+Q3 comparten cuerpo inicial, datos y calendario. Las inicializaciones de
cada pieza son estables entre brazos. Controles PARAM/MAC sustituyen sólo el incremento de Q
cuando P está presente y usan los mismos slots/gates; los controles iguales se deduplican.
Los estáticos con cero parámetros siguen siendo funciones activas y con coste, no relleno inactivo.

AdamW mantiene la configuración histórica: lr 0,0007, weight decay 0,00008, clip 3 y batch 32.
Padres aprenden A durante 256 updates y deben superar 85 % de cualificación antes de abrir B.
Un padre que falle detiene el piloto; no se reemplaza por un padre elegido por resultados.

Adaptación B de 512 pasos, observada a 64, 256 y 512, con curvas cada 64. La referencia propuesta
para la campaña sigue siendo 256. El coste distingue dos adaptaciones candidatas y P adaptada.
No se iguala falsamente cómputo a NOOP: se reportan parámetros/MAC y tiempos por brazo.

## Integridad y datos

Fuentes, catálogo y configuración se congelan antes de producir efectos. Probes usan sólo
a_qual y b_train: hasta 64 llamadas por panel, 32 episodios completos cuando corresponde.
Los descriptores se calculan antes de entrenar candidatos. No incluyen nombres de tareas,
hashes, linajes, efectos observados, controles, lesiones futuras ni etiquetas exteriores.

Las etiquetas exteriores se almacenan para el auditor, no se pasan al predictor como entrada.
Todo el piloto es desarrollo conocido; ningún resultado se llama confirmatorio. Los futuros
programas reservados y sus streams serán nuevos, sin reutilizar estos resultados.

Checkpoints atómicos cada 16 updates y en horizontes: topología, parámetros, gates, optimizador,
RNG CPU/CUDA/Python/NumPy, calendario y metadatos de episodios. Una interrupción reproduce desde
el último límite guardado; no serializa un grafo autograd vivo. Se conservan dos generaciones.
Fallos numéricos se registran y consumen el brazo; un error de infraestructura detiene el runner.

## Análisis y decisión

Se medirán efectos individuales, marginal Q dado P e interacción factorial, precisión absoluta,
pérdida, retención A, repetibilidad entre inicializaciones y oportunidades frente a estáticos.
P sola es NO_ADDITION; NOOP sin P es otro control. Uniforme usa la esperanza sobre las doce
parejas ordenadas de Q; elegir después de dos pruebas sólo consulta B interno.

Los doce bloques, no sus filas, delimitan la evidencia sobre composiciones. Tareas y semillas
compartidas también inducen dependencia. La calibración, atención/refinamiento, receptor P ya
aprendido y reserva confirmatoria no se declaran resueltos al terminar este piloto.

Una calibración técnica CPU/CUDA usa otro namespace y publica únicamente costes. Se elige backend
por throughput y determinismo. Mamba ml-repro-pytorch, hasta doce workers CPU, reservas de 12 GiB
RAM, 6 GiB VRAM y 30 GiB disco; sesiones de hasta dos horas reanudables, sin autoarranque.
