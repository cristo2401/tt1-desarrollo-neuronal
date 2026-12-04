# GALAXY.3 Revisión de objetivos e implementación

15 de octubre de 2026. La base de compatibilidad tiene una implementación y evidencia útil,
pero no está científicamente resuelta. R3 corrige contratos y comparabilidad; no transforma
resultados negativos en positivos ni sustituye GALAXY.3.5 por otra ronda de selección.

## El objetivo acordado

El [plan original](../../PLAN.md), secciones 1, 3, 4 y 8, pide un evaluador de **programa existente,
receptor, ubicación, necesidad, efecto, coste y riesgo**, con incertidumbre y abstención. No pide
que toda primitiva mejore B conservando A ni que GALAXY.3 produzca por sí sola arquitecturas
completas mejores. La utilidad de selección es una prueba importante de ese evaluador, no toda
su definición. Los controles estáticos siguen siendo necesarios para atribuir utilidad estructural.

El [acuerdo multiescala](../../../CONTINUAL_DEVELOPMENT_NORTH_STAR.md) ya reserva GALAXY.3.5
para dependencias entre primitivas, relaciones entre módulos y organismo, atención relacional y
refinamiento acotado. La propuesta de usar ese nombre para una revisión genérica fue imprecisa.
Esta corrección conserva **R3 dentro de GALAXY.3** y mantiene GALAXY.3.5 planificada, sin ejecutarla.

## Cumplimiento del plan

| Requisito original | Implementación y evidencia actual | Estado tras la revisión |
|---|---|---|
| Tipos, recursos e identidad verificables | Core certificado y twins anteriores; consulta estricta R3 | Disponible, no anulable por score |
| Receptor, ubicación y soporte anteriores a decidir | Probes V1/R1 y contrato validado R3 | Corregido y probado en dominio limitado |
| Representación estructural y funcional | Descriptores, MLP ensayadas, árboles seleccionados; índice descriptivo R3 | Disponible; no superioridad de embedding neuronal |
| Equivalencia frente a similitud | Canonicalización existente; comparación e índice explícitos R3 | No se fusionan instancias por cercanía |
| Beneficio B, retención A y retorno | Cabezas congeladas y salidas separadas | Disponibles; utilidad heterogénea |
| Reparación de receptor realmente dañado | Etiquetas de lesiones simuladas y cabeza histórica | API específica pendiente; no se finge observación de daño |
| Memoria episódica | Intervenciones natural/permutado/reset | Señal escasa; calibración insuficiente en V1/R1 |
| Incertidumbre y abstención | Radios históricos y geometría revisada | Instrumentación disponible; garantía seleccionada/OOD no demostrada |
| Seleccionar mejor que reglas simples | V1, R1, R2 y comparación común R3 | Superioridad robusta pendiente |
| Atribuir utilidad a interacción contextual | Ablaciones previas, probes de posición/gradientes | No se demostró de forma suficiente |
| Nuevos programas, contextos y mecanismos por separado | Folds agrupados y reservas de programas; R2 sólo doce linajes | Cobertura parcial; no validación externa |
| Retención interpretable | Bloque V1 coincidente/conflictivo/independiente con señal/control | Ejecutado; conservación no resuelta |
| Coste global y ventaja estructural | Controles de parámetros/MAC, costes parciales | Igualdad top-k no demuestra eficiencia global |
| Parches, genoma y desarrollo continuo | Fuera de GALAXY.3 | GALAXY.4/4.5/5, sin adelantar funciones |

El criterio histórico principal no se rebaja ni se reinterpreta. R2 fue un piloto diagnóstico,
no una nueva evaluación confirmatoria del conjunto de requisitos de GALAXY.3.

## Correcciones implementadas

### Separación temporal de la incertidumbre

V1 excluía `d_*` del beneficio B, pero su distancia de soporte utilizaba todas las características,
incluidas las obtenidas al lesionar un clon. Esa distancia afectaba a su consulta y perfil
conservador, **no al ranking principal de adquisición de la campaña**, que no aplicaba ese veto.
La interfaz R3 elimina estas variables de predicciones anteriores a la lesión y del soporte.
Recalcula el umbral con las mismas características de calibración permitidas. El valor V1 sigue
en 8,789: que el número coincida no elimina la dependencia incorrecta que había en la fórmula.

### Novedades que no inflan el umbral

En R1 el umbral histórico era **1.000.000**: constantes de ajuste, normalizadas con escala mínima
1e−6, tomaban valores nuevos en calibración. El máximo común absorbía esa novedad y podía ocultar
desviaciones de otras variables. R3 separa ambos fenómenos:

- Umbral continuo R1: **12,510**, calculado sin las características constantes.
- Cambio mayor de 1e−5 en una constante: alarma de novedad independiente.
- En calibración R1, 32/384 filas tienen tales novedades; no se convierten en soporte de ajuste
  por haber aparecido en calibración.

Sobre los 1.536 casos comunes, la regla nueva alerta en 32 casos V1 y 160 R1; 128 de los R1
contienen novedades en constantes. Son recuentos diagnósticos, no precisión de un detector OOD:
faltan desafíos controlados para medir falsas alarmas y novedades no detectadas.

### Contrato duro y no mutación

La interfaz V1 aceptaba límites `NaN` porque las comparaciones con ellos no activaban rechazo;
R1 ya validaba finitud. La interfaz común lo impide para ambas versiones. También valida
arquitectura real del receptor, concordancia con la descripción, dtype/dispositivo, panel A de
cualificación y B de entrenamiento, forma y hash de sus tensores, presupuesto y optimizador.
Renombrar un panel final como `b_train` en el diccionario no permite introducirlo.

Toda evaluación que pueda cambiar el modo del modelo se hace sobre un clon. Pruebas específicas
con modos mixtos, gradientes existentes y un probe que lanza una excepción verifican preservación
de pesos, gradientes, modos y RNG. Se mantiene prohibido implantar automáticamente.

### Disponibilidad y equivalencia explícitas

La API de adquisición enmascara reparación y salidas episódicas no aplicables; una salida ausente
no se convierte en cero. El helper de cuantiles devuelve falta de soporte cuando el rango
necesario supera el número de grupos: ocho grupos no justifican por sí solos un radio finito
con el rango conformal nominal 90 %. Esto corrige una esquina del cálculo; no reescribe los radios
históricos ni afirma que las campañas con doce/veinticuatro grupos tuvieran ese caso concreto.

El índice funcional conserva ejemplos distintos aun con distancia cero. La coincidencia de
programas canónicos se distingue de una firma estructural y nunca permite fusionar pesos,
estado o genealogías de dos instancias entrenadas. El índice es descriptivo, no atención ni
una prueba de equivalencia matemática de toda función posible.

## Comparación común que faltaba

Se evaluaron V1/R1 congelados y los modelos OOF R2 sobre **los mismos 1.536 contextos de
transferencia**, 384 decisiones, cuatro opciones y dos adaptaciones internas. No se reentrenó.
La referencia uniforme usa su esperanza exacta sobre las doce parejas ordenadas posibles;
el criterio de elección de cada pareja sólo mira B interno. Esto elimina la variación debida
a elegir una única semilla de muestreo. La política sigue teniendo dos pruebas por ejecución.

| Selector | Ganancia B vs. NOOP | Diferencia frente a uniforme esperado |
|---|---:|---:|
| Uniforme esperado | +0,263 pp | 0 |
| V1 congelada | +0,352 pp | +0,089 pp |
| R1 congelada | +0,364 pp | +0,102 pp |
| R2 rica, profundidad 4 | +0,308 pp | +0,045 pp |
| Regla de mayor tamaño | +0,355 pp | +0,092 pp |

Las siete variantes R2 están publicadas, no sólo la mejor. La comparación no demuestra que
R1 sea globalmente superior: el intervalo descriptivo de R1−uniforme es [−0,002; +0,217] pp,
con sólo doce linajes. V1 da [+0,001; +0,190] pp, pero esto es un diagnóstico posterior entre
varias configuraciones, no un nuevo pase confirmatorio. Los modelos tienen historias de
entrenamiento diferentes y las dos adaptaciones no igualan el coste completo.

La caída del ~1 pp anterior al ~0,3 pp de este catálogo afecta también a modelos antiguos.
Esto apoya que parte de la diferencia procede de las oportunidades del experimento, no de
haber perdido necesariamente esa capacidad en todas las versiones. R1 conserva aquí una
primera recomendación positiva (+0,269 pp), pero no invalida su resultado directo cercano a cero
en su reserva original. **La conclusión es sensibilidad al contexto, no éxito universal.**

Esta tabla evalúa el ranking con comprobación histórica; no aplica el nuevo veto de soporte
de la consulta. No atribuye sus ganancias al arreglo OOD. Los resultados R2 ya se habían visto:
la comparación corrige interpretación y comparabilidad, no reemplaza un test nuevo.

## Qué falta revisar con experimentos nuevos

Las carencias que requieren nuevas observaciones no se pueden arreglar sólo mediante código:

1. **Generalidad y utilidad contextual:** más linajes independientes y cruce equilibrado de las
   mismas piezas con contextos; un comparador fijado antes del test y una reserva nueva.
2. **Calibración por salida y bajo selección:** suficientes celdas episódicas, desafío OOD
   controlado, riesgo entre aceptaciones y curvas riesgo–cobertura. Abstenerse siempre no es éxito.
3. **Reparación real:** contrato separado con receptor ya dañado, diagnóstico disponible y etiquetas
   coherentes; no trasladar sin validación la cabeza de una lesión simulada a daño arbitrario.
4. **Costes y presupuesto de aprendizaje:** ventanas predefinidas, controles estáticos útiles y
   costes operativos completos. La falta de ganancia puede pertenecer al catálogo o al tiempo de
   entrenamiento, además del predictor.

No se inicia una campaña indefinida para perseguir +1 pp. Estas comprobaciones deben fijar alcance,
presupuesto y criterio antes de abrir sus resultados. El objetivo no es que cada primitiva
preserve A; sí que el evaluador tenga un dominio de utilidad y límites comprobados.

## Frontera preservada con GALAXY.3.5

GALAXY.3.5 comparará la base revisada con dependencias entre primitivas, relaciones entre módulos
y contexto global, atención y refinamiento de representaciones acotado. Las interacciones entre
dos piezas necesitan nuevos brazos NOOP, P, Q y P+Q con orden y coste controlados. No pueden
deducirse de este atlas de una sola pieza ni de los pesos de atención.

Producir y revisar parches pertenece a GALAXY.4 y 4.5. Crecimiento continuo, competencia, poda
y homeostasis pertenecen a GALAXY.5. Esta revisión entrega una referencia mejor especificada para
esas comparaciones; no declara superados los requisitos de autonomía ni ejecuta esas fases.

## Verificación y fuentes

**168 pruebas aprobadas**: 35 nuevas y 133 de regresión. Ruff y sintaxis shell comprobados.
Los manifiestos V1/R1/R2 permanecen intactos. No se entrenó, no se usó GPU ni se cerraron servicios.

- [Contrato revisado](./src/galaxy3r3/service.py), [incertidumbre](./src/galaxy3r3/uncertainty.py).
- [Pruebas](./tests/test_review.py), log final (`./artifacts/tests.log`, archivo histórico).
- [Comparación completa](./artifacts/common_benchmark.json), [código](./src/galaxy3r3/benchmark.py).
- [Protocolo y límites](./PROTOCOL.md), [uso y auditoría](./README.md).
