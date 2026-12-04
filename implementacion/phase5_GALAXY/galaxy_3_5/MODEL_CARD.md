# Ficha de dominio — GALAXY.3.5 piloto

## Qué existe

Evaluadores supervisados de compatibilidad entre dos programas certificados, P y Q,
y un receptor procedural. El aprendizaje predice efecto individual B, interacción B
y marginal A. El marginal B se construye como efecto individual más interacción.
No se entrena RL, ADN, un generador de programas ni un controlador de crecimiento.

El receptor es float32, ancho 16, entradas de ocho tokens de 48 características,
salida binaria y dos sitios PRE_BODY/POST_BODY. Dos ramas paralelas reciben la misma
entrada; gates `tanh` y estados P/Q separados. No es composición secuencial Q(P(x)),
competencia dinámica entre ramas ni un organismo de tamaño ilimitado.

Las etiquetas corresponden a AdamW, lr 0,0007, weight decay 0,00008, batch 32,
clip 3 y 256 updates, tras cualificar A. Los modelos no autorizan extrapolar a otro
presupuesto, geometría, optimizador, texto real, imágenes naturales o RL.

## Modelos y evaluación

Trece configuraciones diagnósticas, tres folds, tres semillas: 117 ajustes.
Cada evaluación operativa utiliza un ensemble de tres miembros y se contabiliza así.
La comparación conserva juntos cinco linajes por bloque y separa streams entre
ajuste y evaluación. Sólo 12 bloques y una réplica de datos retenida por mecanismo
en el diagnóstico OOF: no se confunden 384 candidatos retenidos con 384 muestras
independientes. Ningún modelo es todavía un refit final calibrado.

La escalera inicial incluye aditivo, ridge, árbol, MLP, grafo, atención, refinamiento
0/1/3, control sin atención y ablaciones. El anexo añade profundidad sin compartir
pesos, que faltaba en el control inicial. La normalización se aprende sólo en ajuste.
El predictor no recibe hashes, nombres de tareas, genealogías, resultados de
adaptación o etiquetas exteriores como características.

El máximo inicial es 47.091 parámetros asignados por miembro, no necesariamente
todos activos: atención-0 ejecuta 38.547 y la ablación sin relaciones 19.763.
No se usa el tamaño asignado para afirmar igualdad de capacidad activa. El control
independiente tiene 70.899 parámetros por miembro. Los ensembles triplican esos
conteos; cómputo, profundidad y número de parámetros no son equivalentes.

## Consulta

`galaxy35.service.ShadowService` permite recargar un ensemble OOF explícito de las
doce configuraciones iniciales. Es consulta de desarrollo, no selección autónoma.
El anexo independiente sólo se evalúa en su runner. La consulta valida programa,
receptor, soporte previo, presupuesto y límites de coste, reconstruye grafos y
mantiene pesos, modos, gradientes y RNG del receptor.

El soporte permitido es `a_qual` y `b_train`. El ranking propone hasta cuatro Q,
con límites incrementales de Q; devuelve por separado coste de P y parámetros
del receptor. Los costes del verificador son exactos para su modelo de coste,
no mediciones de tiempo de GPU. El coste operativo de verificar dos candidatos
incluye también adaptar P sola: tres adaptaciones, no dos.

Se rechaza usar el predictor F con P ya establecida. Se rechazan topologías,
layouts, horizontes o límites inválidos. No hay intervalos calibrados ni detector
OOD validado: ambas salidas son `None`, no intervalos estrechos o garantías falsas.
Las cabezas de memoria y reparación también son no disponibles. Se exige validación
nueva y `automatic_deployment_allowed` es siempre falso.

## Límites importantes

La puerta cerrada es estrictamente neutral, incluso en estado. Eso deja gradiente
de apertura cuando la salida interna difiere de la entrada, pero **no garantiza**
abrir una rama puramente memorística que inicialmente devuelve la identidad.
El caso está reproducido en `tests/test_state_limitation.py`. Resolverlo exige
un contrato de bootstrap de memoria distinto, versionado y evaluado, no modificar
el checkpoint histórico ni permitir escrituras ocultas sin declararlas.

El catálogo contiene lectores de estado sin escritura; sensibilidad a un estado
inyectado no demuestra construcción de memoria desde cero. Uso causal de estado,
precisión, retención y reaprendizaje son mediciones distintas.

La evidencia es de desarrollo. No acredita superioridad de atención, refinamiento,
primitivas frente a controles estáticos, conservación general ni avance automático
a GALAXY.4. La cohorte E tiene infraestructura probada, pero no resultados científicos.
