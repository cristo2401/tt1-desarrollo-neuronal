# GALAXY.3 V1 Protocolo ejecutable de apertura exploratoria

Implementa el plan del 15 de octubre de 2026 mediante la autorización posterior del usuario.
Conserva todos los gates históricos y la física core-only R2. No abre GALAXY.3.5, ADN ni RL.

## Decisiones anteriores a observar nuevos resultados

El catálogo contiene doce piezas de desarrollo y veinticuatro reservadas, seleccionadas sin
observar nuevas métricas. Reconstruye las cadenas de eventos originales y une ancestros,
equivalencias semánticas y firmas de operaciones que ignoran anchos. La reserva excluye familias
y linajes usados en desarrollo. Esta firma conservadora no certifica equivalencia matemática.

Al unir esas familias con datos y linajes compartidos aparecen tres componentes históricos,
no cuatro particiones independientes. Se usan tres folds por layout para elegir modelos.
Es una validación exigente de extrapolación entre layouts, no un split aleatorio de filas.
Para calibración se reserva una pieza de familia poco representada por layout, elegida sólo
por recuentos y hash; se purgan su familia, fuente y las semillas de esa calibración del ajuste.
La calibración tiene 36 contextos y doce grupos de datos. El test posterior tiene familias
completamente separadas de todo este desarrollo.

## Matrices y entrenamiento

- Desarrollo cruzado: 288 contextos nuevos, además de las 864 observaciones históricas.
- Ruido: 24 repeticiones adicionales, dos inicializaciones nuevas para un contexto prefijado
  de cada pieza de desarrollo. Comparten datos, padre y batches para aislar inicialización.
- Reserva: 768 contextos, 24 piezas, 96 elecciones y 48 celdas mecanismo–semilla. Es una
  evaluación prospectiva exploratoria condicionada a un catálogo pequeño, no confirmación externa.
- Ambigüedad de tarea: 96 contextos con señal/control, fuera del resultado principal.

Las semillas se separan por cohort, mecanismo, réplica y rol; CUE/NO_CUE y repeticiones de ruido
comparten intencionadamente sus controles. Los twins usan AdamW y 256 pasos para A y B, 128 para
retorno y reparación. La lesión Bernoulli 0,50 se aplica al receptor aprendido, no al bloque.
Se conservan dominio A≥85%, daño≥10 pp y precisión dañada≥52%. No calificar excluye sólo la
interpretación correspondiente, no borra el registro; dominio insuficiente de desarrollo impide
abrir la reserva. Los presupuestos proceden de la calibración R1.4-R2, no de eficacia nueva.

## Predicción y selección

Características estrictamente anteriores a insertar: estructura, recursos exactos, receptor y
64 ejemplos de A más 64 de B. Los probes universales usan 16 entradas sintéticas independientes.
El diagnóstico del padre lesionado se marca con prefijo `d_` y sólo entra en la salida de reparación.
No se usan nombres de tarea, origen de búsqueda, campeón/no campeón, etiquetas finales ni hashes
como variables predictoras. Una tarea conocida por nombre no forma parte del predictor principal.

Se comparan cero, media, ridge, vecinos, árboles pequeños y MLP de dos codificadores. Las MLP
ensamblan tres inicializaciones, 160 épocas cada una, sin parada por resultados reservados.
El criterio de elección en desarrollo es MAE de adquisición agrupado por datos. Hay ablaciones
de recursos, programa, contexto y descriptores funcionales. La atribución a la interacción y la
superioridad neuronal se informan por separado de la utilidad de seleccionar.

Calibración: residuos máximos por grupo, nivel nominal 90%, mínimo ocho grupos por salida.
Las salidas episódicas sin soporte suficiente se declaran no calibradas. No se aprende un
clasificador numérico con una única clase ni se promete cobertura OOD. La distancia de soporte
se estima sólo con desarrollo. No se permite despliegue conservador automático por esta tanda.

Antes de las adaptaciones reservadas se sellan predicciones y ranking. El selector sólo abre
archivos `selection_inner.json` de hasta dos candidatos. Elige con B interno, o NOOP si ninguno
mejora; el perfil conservador exige también límites de beneficio/daño y la comprobación interna
de retención. Después se publica una elección inmutable y sólo entonces se analizan los archivos
con resultados exteriores. Los candidatos fallidos consumen prueba y no se reemplazan por otra.

El baseline principal será el mejor en desarrollo entre referencias no contextuales. Se informa
también uniforme, regla de tamaño, NOOP y perfil conservador. La comparación principal es ganancia
B del selector frente al baseline fijado: media≥1 pp y límite inferior de intervalo bootstrap
jerárquico aproximado 95%>0. Se promedian receptores dentro de mecanismo–semilla, con 20.000
remuestreos. Es condicional a las 24 piezas, no una inferencia sobre todas las arquitecturas.
Dos adaptaciones no igualan coste global; probes, modelos y auditoría se contabilizan aparte.

Una sola inicialización por contexto y cuatro semillas por mecanismo limitan la precisión. No
hay garantía anticipada de potencia para 1 pp; se mantiene el carácter exploratorio y se informará
el intervalo completo. No ampliar la reserva, cambiar umbrales o reentrenar sobre sus resultados.
El perfil conservador requiere calibración y soporte de decisiones aceptadas; menos de veinte
grupos aceptados es insuficiente. La tasa de daño tolerable propuesta es 10%, pero esta tanda
no concede autonomía aunque su estimación puntual resulte favorable.

## Operación y evidencia

Se congela código, tests, configuración, entorno e inputs antes del desarrollo. Otro freeze
incluye modelo, catálogo, particiones y calibración antes de la reserva. Los archivos anteriores
no se modifican. Un fallo de control o integridad detiene nuevos trabajos; una inestabilidad
del candidato se registra sin reemplazo, y los controles todavía se ejecutan.

Mamba `ml-repro-pytorch`, hasta doce trabajadores CPU, margen de RAM/disco y comparación técnica
CPU/CUDA antes de elegir dispositivo. Sesiones de dos horas reanudables, checkpoints completos
cada 16 pasos de twins y por época del predictor. No se configura autoarranque ni se cierran
servicios ajenos. Los resultados de reserva no autorizan por sí mismos GALAXY.4.
