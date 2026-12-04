# GALAXY.3-R2 — Resultado del piloto

15 de octubre de 2026. **Piloto completado; selector superior no demostrado; sin avance a
GALAXY.4.** Código y protocolo congelados antes del entrenamiento.

## Conclusión principal

La distinción propuesta por el usuario es correcta: las primitivas no tienen como objetivo
intrínseco aprender B sin olvidar A. Son material composicional. El programa construido con
ellas puede aportar capacidad; GALAXY.3 debe anticipar su utilidad contextual y sus riesgos;
ADN y homeostasis deberán decidir cómo gestionar crecimiento, interferencia y conservación.

R2 implementa esta separación, pero **no demuestra todavía mejores modelos en promedio ni un
selector aprendido superior**. Hay ventajas locales repetidas y mutaciones útiles. La mayor
parte de la ganancia de las políticas aparece al comprobar adaptaciones internas, no en su
primera recomendación sin comprobar. El problema de selección no desaparece al retirar A.
Además, el objetivo principal de R1 ya era B: no se puede atribuir retrospectivamente su fallo
principal a un veto de retención ni cambiar sus conclusiones.

## Qué se ejecutó

- 48 programas nuevos, doce linajes: una raíz y tres mutaciones funcionalmente distintas.
- 3.072 contextos, 1.536 desde cero y 1.536 de transferencia; 768 pools de decisión.
- 768 receptores iniciales. Los **384/384** de transferencia calificaron A antes de B.
- 1.984 trayectorias de control únicas, compartidas cuando su identidad era idéntica.
- Siete configuraciones aprendidas, cuatro folds que separan linajes y semillas de datos.
- **Cero fallos numéricos principales y cero fallos de diagnóstico secundario** registrados.
- **133 pruebas automatizadas aprobadas**: neutralidad, preservación de pesos/RNG en probes,
  reanudación del ranker y prueba explícita de que A no puede vetar la selección por B.

La etapa de contextos, incluidos padres/probes/controles, tardó aproximadamente 4,1 minutos
con doce trabajadores CPU, medidos entre freeze y `completed.json`. Son carriers pequeños
8×48 y entrenamientos de 256 actualizaciones, no una campaña equivalente en duración o alcance
a las anteriores. Hubo 1.392.640 actualizaciones en total, incluyendo controles y aprendizaje A.
Los artefactos ocupan aproximadamente 0,86 GB. No se usó la GPU ni se cerraron servicios ajenos.

## 1. Calidad de todas las piezas, sin seleccionar ganadores

Las diferencias se expresan en **puntos porcentuales de precisión final B**.

| Régimen | Precisión candidato | Precisión NOOP | Diferencia vs. NOOP | Diferencia vs. estático igualado |
|---|---:|---:|---:|---:|
| Desde cero | 60,957 % | 61,082 % | −0,125 pp | −0,353 pp |
| Transferencia A→B | 58,209 % | 58,203 % | +0,007 pp | −1,332 pp |

En esta matriz coinciden los controles de parámetros y MAC; no son dos corroboraciones
independientes. Tampoco se igualan todos los costes reales de ejecución, probes o aprendizaje
del selector. Los resultados no acreditan superioridad media sobre los estáticos. No se exige
que un catálogo aleatorio mejore universalmente, pero estos controles deben seguir siendo la
referencia cuando se afirme que una arquitectura nueva es mejor.

## 2. Variación local aprovechable, con límites

Con los mismos datos y dos inicializaciones distintas:

- Desde cero, **26 de 768 comparaciones** superaron NOOP en más de 0,5 pp en ambas inicializaciones.
  Corresponden a doce programas de seis linajes, no a 26 descubrimientos independientes.
- En transferencia, **50 de 768** lo hicieron: trece programas de siete linajes.
- Hubo 29 y 37 contrastes hijo−raíz, respectivamente, con mejoras mayores de 0,5 pp en ambas
  inicializaciones. Mejorar a la raíz no implica necesariamente superar NOOP o un estático.

La correlación entre efectos de ambas inicializaciones fue 0,728 desde cero y 0,640 en
transferencia. Cuando alguna inicialización tenía un efecto absoluto mayor de 0,5 pp, la
coincidencia de signo fue sólo 62,1 % y 66,3 %. La diferencia absoluta media entre
inicializaciones fue 0,443 y 0,586 pp. **Existe señal, pero la robustez no es uniforme.**

El rango medio entre las cuatro alternativas locales fue 1,091 y 1,357 pp. Un diagnóstico
posterior estima que un oráculo que viera los resultados finales podría ganar como máximo
+0,441 y +0,699 pp de media en estos pools, incluyendo NOOP. No es una política utilizable
ni un límite del lenguaje: describe únicamente este catálogo y estos entrenamientos.

## 3. Selección: la mejora aprendida sigue sin demostrarse

Todas las políticas siguientes disponen de dos adaptaciones internas de candidatos y eligen
por B con NOOP como alternativa. Se agregan ambos regímenes.

| Política | Ganancia B vs. NOOP | Primera recomendación sin comprobación |
|---|---:|---:|
| Uniforme | +0,222 pp | −0,066 pp |
| Preferir mayor tamaño | +0,286 pp | +0,108 pp |
| Preferir menor tamaño | +0,093 pp | 0,000 pp |
| Árboles ricos, profundidad 4 | +0,243 pp | −0,097 pp |
| Ranking lineal por pares | +0,124 pp | −0,260 pp |

La configuración rica de profundidad 4 tiene la mejor media entre las siete aprendidas,
pero se la identifica después de observar la validación: **no se promueve como ganadora**.
Supera uniforme sólo +0,013 pp desde cero y +0,028 pp en transferencia. Los intervalos
exploratorios del 95 %, remuestreando linajes dentro de layout, son [−0,058; +0,087] y
[−0,129; +0,201] pp. Ambos incluyen cero. No hay corrección por múltiples configuraciones
ni test nuevo independiente. La regla de mayor tamaño tiene una media superior a todas
las configuraciones aprendidas.

Un diagnóstico posterior refuerza la cautela: el error absoluto de predicción B del modelo rico
es 0,571/0,716 pp, peor que predecir siempre efecto cero (0,489/0,612 pp). Su acierto al ordenar
pares del mismo pool separados por más de 0,5 pp es 54,8 %/49,4 %. Predecir efectos absolutos
y ordenar alternativas son problemas distintos; ninguno queda resuelto aquí. La regla de
menor tamaño se abstiene en su versión directa por su puntuación frente a NOOP: el 0,000
de esa columna no significa un predictor exacto.

## 4. Retención, estado y robustez no se confunden

En transferencia, A pasa de 94,197 % antes de B a 67,225 % después, promediando candidatos;
la diferencia contra NOOP, que también aprende B, es −1,553 pp. Esta pérdida **no se usa para
descalificar automáticamente una pieza ni para seleccionar B**. Se registra para que futuros
controladores puedan aprender a reconocer y gestionar interferencia.

La perturbación gaussiana σ=0,1 no muestra una ventaja general: diferencias medias
candidato−NOOP de −0,107 pp desde cero y +0,020 pp en transferencia. Mantener etiquetas al
perturbar no garantiza preservar la regla de la tarea; no es robustez certificada.

En los diagnósticos episódicos, permutar estado reduce la precisión media aproximadamente
0,355/0,342 pp. En SEQUENCE la diferencia es 1,069/1,010 pp; en SET y GRID es cercana a cero.
Esto sugiere uso causal de estado en parte de los casos; **no demuestra retención de A,
memoria general ni resolución de la tarea episódica**. Son ejes separados.

## Qué se mejoró y qué falta

Mejoró el experimento: variantes locales diferentes en probes, repetición por inicialización,
evaluación desde cero, objetivos separados, controles pareados y ranking reproducible.
No corresponde afirmar que mejoró de forma demostrada el rendimiento del selector ni comparar
directamente sus medias con R1, que tenía otro catálogo y evaluación.

Antes de ampliar la complejidad del predictor, propondría una revisión nueva con estas prioridades:

1. **Más diversidad independiente, no sólo contextos repetidos.** Hay doce linajes, no 3.072
   mecanismos independientes. Cruzar más raíces con paneles compartidos durante el desarrollo
   permite separar efectos de programa y de datos; reservar linajes y datos nuevos para el test.
2. **Comprobar ventaja arquitectónica útil.** Explorar vecindarios con controles estáticos
   fuertes, sin filtrar por resultados del futuro test. Conservar negativos y exploración
   aleatoria; medir efecto respecto del coste y especialización entre tareas.
3. **Distinguir poco entrenamiento, tarea difícil y pieza inútil.** Curvas pareadas a varios
   presupuestos fijados previamente, sin aumentar pasos sólo a casos que parezcan prometer.
   La baja precisión en varias familias no se corrige simplemente añadiendo atención al selector.
4. **Compatibilidad por utilidad y riesgo separados.** Comparar ranking local, modelos de efecto
   y probes relacionales con baselines simples. Evaluar calibración y abstención en datos
   separados antes de decisiones autónomas. No introducir un veto A universal.
5. **Comprobación independiente fijada de antemano.** Igualar presupuesto de selección, contar
   todos los costes y contrastar contra uniforme, tamaño, NOOP y estáticos. No declarar éxito
   eligiendo retrospectivamente la métrica o configuración más favorable.

Son propuestas, no campañas iniciadas. No se modifica GALAXY.4/5 ni se implementa todavía el
controlador que resuelva conservación. El piloto acaba aquí, con resultados y checkpoints
guardados y sin entrenamiento pendiente.

## Trazabilidad

- [Protocolo congelado](./PROTOCOL.md), [código y uso](./README.md).
- [Análisis principal](./artifacts/analysis.json), [selección OOF](./artifacts/learning/summary.json).
- [Diagnósticos posteriores descriptivos](./artifacts/posthoc_diagnostics.json), calculados por
  [diagnostics.py](./analysis/diagnostics.py), sin realimentar el aprendizaje.
- Pruebas finales (`./artifacts/test_final.log`, archivo histórico), auditoría de R1 (`./artifacts/predecessor_audit.log`, archivo histórico).
- `./audit.sh` verifica tanto la entrega histórica R1 como la entrega local R2.

La guía de documentación utilizada ayudó a separar hechos medidos, interpretaciones,
responsabilidades y decisiones pendientes; no alteró los criterios para convertir resultados
desfavorables en favorables.
