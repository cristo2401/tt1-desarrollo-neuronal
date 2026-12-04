# Protocolo preregistrado — Phase 4.75

Estado inicial: **PREREGISTRADO, NO EJECUTADO**. Schema `4.75.0`.

## Pregunta

Phase 4.7 mejoró el fitness frente a 4.6 y la heurística, pero su razón global de
parámetros-paso fue `1.218` y no podó ninguna rama dormida. Phase 4.75 pregunta si cerrar esas dos
fallas mediante cobertura dirigida, una decisión de poda en dos etapas y presupuestos duros conserva
la mejora adquirida. No introduce routing ni RL; será el baseline y dataset curricular de 4.8.

## Hipótesis y mecanismo congelado

1. La redundancia funcional ya separa ramas dormidas de activas; la falla está en comparar un reward
   de poda ruidoso con el UCB de NOOP.
2. Se aprende en descubrimiento un umbral de seguridad de poda que maximiza balanced accuracy y se
   exige un límite inferior Wilson de probabilidad segura de `0.80`.
3. Si PRUNE es válido, supera ese gate y el rollback transaccional confirma daño `<=0.01`, se permite
   como reclamación segura de recursos. Las otras acciones conservan Extra-Trees por acción, IPW y
   selección LCB contra UCB de NOOP.
4. Pequeñas excursiones dinámicas fuera de soporte se recortan y auditan; excursiones superiores a
   10% del rango fuerzan NOOP. La complejidad estática nunca se extrapola.
5. Cada familia tiene un máximo de crecimiento y de presión computacional congelado. Son restricciones,
   no términos que el predictor pueda intercambiar por accuracy.

## Descubrimiento

Se heredan como datos históricos sellados las 408 transiciones aleatorias de 4.7. Se agregan vidas
aleatorias nuevas en Fashion EVO, Text20, HAR, K49 y CIFAR, siempre con decisión aleatoria seguida
de NOOP de recuperación y propensión exacta. Un banco dirigido independiente crea ramas dormidas y
activas en tres anchuras, calcula redundancia, intenta PRUNE mediante la transacción real y registra
éxito, daño y liberación de parámetros. Se exigen al menos 800 transiciones, 240 PRUNE, 100 podas
seguras y 100 inseguras. El modelo y el calibrador se congelan antes de evaluación.

La colección dirigida identifica seguridad bajo esas intervenciones, no efectos individuales en una
vida natural. El reward general sigue siendo factual aleatorizado multihorizonte con IPW.

## Evaluación

Doce seeds nuevos, tres linajes y cinco familias forman 180 celdas. Cada una ejecuta siete condiciones:
4.75 completa, 4.75 sin poda, 4.7 congelada, heurística G20, no-growth, random seguro con el mismo
presupuesto y estática pareada. Total preregistrado: **1260 vidas**. Fashion usa T_META; ningún test
oficial ni split llamado validation puede cargarse. No hay actualización del controlador.

Una sonda confirmatoria separada usa 12 seeds, dos anchuras y ramas dormidas/activas: 48 pruebas.

## Gate

Además de integridad total, Phase 4.75 exige simultáneamente: Fashion no peor que 4.7 por más de
`0.002`; media macro no inferior a 4.7; superar random en 4/5 familias; razón de parámetros-paso
`<=1.05` frente a heurística; ganar a estática en al menos 50% de Fashion; podar `>=70%` de ramas
dormidas y `<=10%` de activas; daño aceptado `<=0.01`; OOD del controlador `<=15%`.

Veredictos: `P4_75_PASSED`, `PARTIAL_POSITIVE`, `NEGATIVE_VALID`, `INVALID` o
`DISCOVERY_INSUFFICIENT`. No se ajustará ningún umbral después de observar evaluación.

