# Protocolo B/C — Banco funcional y selector, antes de crear datos nuevos

Las dos familias pasaron A. Se conserva **PRE_BODY** por la regla preespecificada,
no se escoge POST por tener mejor puntuación. Ningún testigo o resultado humano
es accesible al proceso científico. Esta campaña prueba descubrimiento en dos
familias sintéticas; no anuncia generalización a seis familias ni a datos reales.

## Fábrica

Por bloque: P y raíz Q nuevos G0, 768 parámetros; A 256 pasos y calificación
>=85%, sin reemplazos. Banco común de 256 hashes físicos únicos, máximo 4000
intentos. Cada cuarto intento parte de una raíz aleatoria G1 nueva; los demás
parten de Q. Profundidad 1/2/4/8 elegida uniformemente; mutaciones G1/M1 y límites
físicos heredados (Q <=3072 parámetros, <=250000 MAC, estado <=65536 bytes,
activaciones <=4 MiB, <=128 nodos). Registrar intentos y rechazos completos.

Tres selecciones de ocho programas del **mismo banco**:

- UNIFORM: muestreo sin reemplazo con semilla independiente.
- GENETIC: farthest-first del encoding genético ordenado de 80 componentes.
- FUNCTIONAL: archivo por comportamiento, alternando categorías con/sin estado
  funcional, luego celdas de alcance espacial y sensibilidad del promedio al
  orden. Dentro de cada celda, preferir respuesta de escala moderada y gradiente
  no nulo; desempatar por hash. Es un archivo de calidad-diversidad sobre un banco
  fijo, **no** evolución MAP-Elites adaptativa ni generador neuronal.

Descriptores sin etiquetas de tareas: tres inicializaciones y entradas sintéticas
fijas; perturbación de un token, inversión de orden, cambio de estado producido
por entradas diferentes, magnitud de salida/residuo y gradiente. Un estado
funcional exige camino input→write→read→output **y** efecto numérico robusto en
las tres inicializaciones. No premiar WRITE_STATE ni cantidad de estado por sí
solas. No se afirma que un descriptor causal sin etiquetas pruebe memoria útil.

Cada selección incluye además NOOP. Prueba de 256 pasos (64/128/256) y ajuste
independiente de 1024 pasos desde el mismo padre. B=4096, inner=1024. Todos usan
el mismo stream por bloque/fase y gates neutros. Cada método gasta lógicamente
9*256+1024=3328 pasos de adaptación; banco/descriptor y preentrenamiento del
selector son costes adicionales declarados. No afirmar igualdad de MAC.

## Puertas de desarrollo

Primeros ocho bloques de entrenamiento por familia: piloto, nunca evaluación.
Retener una familia si el mejor candidato inner del conjunto de las tres
selecciones supera NOOP >=2 puntos medios y gana en >=6/8 bloques. En memoria,
exigir además candidatos con ganancia B >=2 puntos y efecto útil de reset Q
>=2 puntos en al menos 2/8 bloques. La búsqueda no ve los controles humanos.

Si no pasa, detener esa familia sin bajar umbrales ni cambiar banco. Si alguna
pasa, ampliar a 16 bloques train por familia retenida. Entrenar selectores sólo
si en alguna familia retenida FUNCTIONAL tiene oportunidad: oracle inner a 1024
menos selección BEST256 >=.5 puntos medios y rango de resultados finales >=1
punto en >=6/8 bloques. Esto decide ejecutar C, no demuestra que C mejore.

## Selector C

Dos objetivos, misma arquitectura y datos: MSE del delta B frente a NOOP y RANK
por pares del **mismo contexto**, excluyendo empates <=.5 puntos. No mezclar
pares entre padres/familias. Cada contexto tiene el mismo peso; deduplicar
candidatos compartidos entre fábricas. Tres semillas, ensemble de puntuaciones.
MLP 322→64 tanh→32 tanh→1; AdamW lr .001 wd .0001, clip 3, 600 pasos fijos.
Sin ajustar hiperparámetros ni escoger semillas según evaluación.

Features: representación ordenada de Q/P/raíz, costes, contexto train, curvas
64/128/256, cierre de gate Q, diez descriptores funcionales y cuatro mediciones
de memoria inner a 256. Normalización sólo train. No usar final/outer como
feature. Target final inner train; eval final se calcula después de sellar todas
las decisiones. Comparadores BEST256, SIZE, RANDOM, NOOP y estático igualado
en parámetros al elegido por FUNCTIONAL/BEST256.

## Evaluación nueva

16 bloques nuevos por familia retenida. Sellar modelos antes de crear padres
eval; decidir con probes, sellar todas las decisiones antes de finales. Outer
1024 se genera únicamente en el auditor, después del cierre científico.

Hipótesis de fábrica: FUNCTIONAL/BEST256−GENETIC/BEST256 y
FUNCTIONAL/BEST256−UNIFORM/BEST256 >=.5 puntos cada una, ambos límites inferiores
95% >0 y diferencias medias no negativas en cada familia, cobertura >=90%.
Ambas condiciones deben cumplirse para afirmar mejora de la fábrica.

Hipótesis de selector (si ejecutado): FUNCTIONAL/RANK−FUNCTIONAL/BEST256 >=.5
puntos, límite inferior 95% >0 y medias no negativas por familia. Superioridad
del objetivo ranking requiere además RANK−MSE >0 con límite inferior >0.
Son hipótesis separadas; todos los demás contrastes son secundarios.

Bootstrap pareado estratificado por familia, 10000 remuestreos; bloques como N,
no candidatos/semillas/episodios. Reportar A, B, memoria causal Q/todo el estado,
parámetros, MAC/estado de Q, actualizaciones, ejemplos y tiempo. Oracles sólo
como techo retrospectivo del banco finito, nunca como método desplegable.

Checkpoints cada 16 pasos y cada 25 pasos del selector, registros inmutables,
sello de fuentes/dependencias antes de B. Presupuesto conjunto A+B/C <=7200 s
de sesiones, <=20 GiB. No abrir GALAXY.5 ni reutilizar reservados históricos.
